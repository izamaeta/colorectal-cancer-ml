"""Logistic regression, stage 2: C grid search and probability calibration."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from crc import config, data, evaluate, plots
from crc.estimators import calibrated, lr_pipeline
from crc.io import save_json

NAME = "Logistic Regression"
C_GRID = [0.01, 0.1, 1, 10]


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lr", "stage2")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 2 tuning", X_tr, X_te, y_tr, y_te)

    gs = GridSearchCV(lr_pipeline(), {"lr__C": C_GRID}, scoring="roc_auc",
                      cv=evaluate.skf(), return_train_score=True)
    gs.fit(X_tr, y_tr)
    res = pd.DataFrame(gs.cv_results_)
    res.to_csv(out / "gridsearch_results.csv", index=False)
    best_C = float(gs.best_params_["lr__C"])
    print(f"Best C = {best_C} (CV AUC = {gs.best_score_:.3f})")

    plt.figure(figsize=(7, 5))
    for split, style in (("train", "o--"), ("test", "o-")):
        plt.errorbar(C_GRID, res[f"mean_{split}_score"], yerr=res[f"std_{split}_score"],
                     fmt=style, capsize=4, label="Train" if split == "train" else "Validation")
    plt.xscale("log"); plt.xlabel("C"); plt.ylabel("ROC AUC")
    plt.title(f"Grid Search - {NAME}"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out / "gridsearch_curve.png", dpi=plots.DPI); plt.close()

    base = lr_pipeline(C=best_C)
    fitted, probas, briers, method = evaluate.calibration_candidates(
        base, X_tr, y_tr, X_te, y_te, cv=5, make_calibrated=calibrated)
    print(f"Brier by calibration: {briers} -> selected '{method}'")
    labeled = evaluate.proba_labels(probas)
    plots.calibration(y_te, labeled, NAME, 10, out / "calibration_comparison.png")
    plots.roc_comparison(y_te, labeled, NAME, out / "roc_comparison.png")

    coef = fitted["none"].named_steps["lr"].coef_[0]
    order = np.argsort(coef)
    plots.barh(X.columns[order], coef[order],
               ["#d62728" if c > 0 else "#1f77b4" for c in coef[order]],
               "Coefficient (standardized features)", f"Coefficients - {NAME} (C={best_C})",
               out / "coefficients_tuned.png")

    test = evaluate.test_report(y_te, probas[method], NAME, out, suffix="_final")
    save_json({"best_C": best_C, "calibration_method_selected": method,
               "brier_by_method": briers, "youden_threshold_final": test["youden_threshold"]},
              out / "best_params.json")


if __name__ == "__main__":
    main()
