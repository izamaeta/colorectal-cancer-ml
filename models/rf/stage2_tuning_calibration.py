"""Random forest, stage 2: hyperparameter grid search and calibration."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV

from crc import config, data, evaluate, plots
from crc.estimators import calibrated, rf_classifier
from crc.io import save_json

NAME = "Random Forest"
PARAM_GRID = {
    "n_estimators": [200, 500, 1000],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2"],
}
QUICK_GRID = {"n_estimators": [50], "max_depth": [None, 5], "min_samples_leaf": [1, 2],
              "max_features": ["sqrt"]}


def grid_heatmap(res, best, path):
    sub = res[(res.param_n_estimators == best["n_estimators"])
              & (res.param_max_features == best["max_features"])].copy()
    sub["depth"] = sub.param_max_depth.apply(lambda d: "None" if pd.isna(d) else str(int(d)))
    pivot = sub.pivot_table(index="depth", columns="param_min_samples_leaf",
                            values="mean_test_score")
    plt.figure(figsize=(6.5, 4.5))
    plt.imshow(pivot.values, cmap="viridis", aspect="auto")
    plt.colorbar(label="CV ROC AUC")
    plt.xticks(range(pivot.shape[1]), pivot.columns); plt.yticks(range(pivot.shape[0]), pivot.index)
    for (i, j), v in pd.DataFrame(pivot.values).stack().items():
        plt.text(j, i, f"{v:.3f}", ha="center", va="center", color="white", fontsize=9)
    plt.xlabel("min_samples_leaf"); plt.ylabel("max_depth")
    plt.title(f"Grid Search - {NAME}\n(n_estimators={best['n_estimators']}, "
              f"max_features={best['max_features']})")
    plt.tight_layout(); plt.savefig(path, dpi=plots.DPI); plt.close()


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "rf", "stage2")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 2 tuning", X_tr, X_te, y_tr, y_te)

    grid = QUICK_GRID if config.QUICK else PARAM_GRID
    gs = GridSearchCV(rf_classifier(), grid, scoring="roc_auc", cv=evaluate.skf(),
                      return_train_score=True)
    gs.fit(X_tr.values, y_tr)
    res = pd.DataFrame(gs.cv_results_)
    res.drop(columns="params").to_csv(out / "gridsearch_results.csv", index=False)
    best = gs.best_params_
    print(f"Best params: {best} (CV AUC = {gs.best_score_:.3f})")
    grid_heatmap(res, best, out / "gridsearch_heatmap.png")

    _, probas, briers, method = evaluate.calibration_candidates(
        rf_classifier(**best), X_tr.values, y_tr, X_te.values, y_te, cv=evaluate.skf(),
        make_calibrated=calibrated)
    print(f"Brier by calibration: {briers} -> selected '{method}'")
    labeled = evaluate.proba_labels(probas)
    plots.calibration(y_te, labeled, NAME, 5, out / "calibration_comparison.png")
    plots.roc_comparison(y_te, labeled, NAME, out / "roc_comparison.png")

    test = evaluate.test_report(y_te, probas[method], NAME, out, suffix="_final")
    save_json({"rf_params": best, "calibration_method_selected": method,
               "brier_by_method": briers, "youden_threshold_final": test["youden_threshold"]},
              out / "best_params.json")


if __name__ == "__main__":
    main()
