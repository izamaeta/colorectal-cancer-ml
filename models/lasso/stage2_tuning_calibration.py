"""Lasso, stage 2: C grid search, regularization path and calibration.

The final C and calibration are CLI arguments so a sparser model than the
grid optimum can be chosen deliberately (see docs/design.md).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from crc import config, data, evaluate, plots
from crc.estimators import calibrated, lasso_pipeline
from crc.io import save_json

from common import active_features, coef_colors, sorted_coefs

NAME = "Lasso"
C_GRID = [0.001, 0.01, 0.1, 1, 10]
PATH_CS = np.logspace(-3, 1, 30)
N_HIGHLIGHT = 6


def regularization_path(X_tr, y_tr, features, path):
    coefs = np.array([clone(lasso_pipeline(C=c)).fit(X_tr, y_tr).named_steps["lasso"].coef_[0]
                      for c in PATH_CS])
    first_active = [next((i for i, v in enumerate(coefs[:, j]) if abs(v) > 1e-10), len(PATH_CS))
                    for j in range(len(features))]
    highlight = set(np.argsort(first_active)[:N_HIGHLIGHT])
    plt.figure(figsize=(9, 6))
    for j, f in enumerate(features):
        if j in highlight:
            plt.plot(PATH_CS, coefs[:, j], lw=2, label=f)
        else:
            plt.plot(PATH_CS, coefs[:, j], lw=0.8, color="lightgray")
    plt.xscale("log"); plt.axhline(0, color="black", lw=0.6)
    plt.xlabel("C (inverse regularization strength)"); plt.ylabel("Coefficient")
    plt.title(f"Regularization Path - {NAME}\n(colored: first {N_HIGHLIGHT} features to enter)")
    plt.legend(fontsize=8, loc="upper left"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=plots.DPI); plt.close()


def main():
    p = config.build_parser(__doc__)
    p.add_argument("--C", type=float, default=0.1, help="C of the final model.")
    p.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid",
                   help="Calibration of the final model.")
    args = p.parse_args()
    out = config.stage_dir(args.out, "lasso", "stage2")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 2 tuning", X_tr, X_te, y_tr, y_te)
    features = list(X.columns)

    gs = GridSearchCV(lasso_pipeline(), {"lasso__C": C_GRID}, scoring="roc_auc",
                      cv=evaluate.skf(), return_train_score=True)
    gs.fit(X_tr, y_tr)
    grid_C = float(gs.best_params_["lasso__C"])
    res = pd.DataFrame(gs.cv_results_)
    rows = []
    for c, mean, std, tr in zip(C_GRID, res.mean_test_score, res.std_test_score,
                                res.mean_train_score):
        coef = lasso_pipeline(C=c).fit(X_tr, y_tr).named_steps["lasso"].coef_[0]
        act = active_features(coef, features)
        rows.append({"C": c, "cv_auc_mean": mean, "cv_auc_std": std, "train_auc_mean": tr,
                     "n_active": len(act), "active_features": ", ".join(act)})
    robustness = pd.DataFrame(rows)
    robustness.to_csv(out / "c_robustness.csv", index=False)
    print(robustness.drop(columns="active_features").round(3).to_string(index=False))
    print(f"Grid-best C = {grid_C}; selected C = {args.C}")

    regularization_path(X_tr, y_tr, features, out / "regularization_path.png")

    _, probas, briers, best = evaluate.calibration_candidates(
        lasso_pipeline(C=grid_C), X_tr, y_tr, X_te, y_te, cv=5, make_calibrated=calibrated)
    plots.calibration(y_te, evaluate.proba_labels(probas), f"{NAME} (C={grid_C})", 5,
                      out / "calibration_comparison.png")

    final = calibrated(lasso_pipeline(C=args.C), args.calibration).fit(X_tr, y_tr)
    proba = final.predict_proba(X_te)[:, 1]
    test = evaluate.test_report(y_te, proba, NAME, out, suffix="_final")

    coef = lasso_pipeline(C=args.C).fit(X_tr, y_tr).named_steps["lasso"].coef_[0]
    labels, values = sorted_coefs(coef, features)
    plots.barh(labels, values, coef_colors(values), "Coefficient (standardized features)",
               f"Coefficients - {NAME} (C={args.C}, grey = zeroed)", out / "coefficients_final.png")

    save_json({"best_C": args.C, "calibration_method_selected": args.calibration,
               "grid_best_C": grid_C, "grid_best_calibration_by_brier": best,
               "brier_by_method_at_grid_C": briers,
               "active_features": active_features(coef, features),
               "youden_threshold_final": test["youden_threshold"]},
              out / "best_params.json")


if __name__ == "__main__":
    main()
