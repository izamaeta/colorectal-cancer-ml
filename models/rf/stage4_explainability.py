"""Random forest, stage 4: TreeSHAP explanations and Gini vs SHAP comparison."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from crc import config, data, explain, plots
from crc.estimators import rf_classifier
from crc.io import load_json

NAME = "Random Forest"
DEPENDENCE_FEATURES = ["BATIN BT BULGUSU_3", "YAŞ"]


def class1(values):
    """Positive-class SHAP values regardless of the shap output layout."""
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "rf", "stage4")
    params = load_json(args.out / "rf" / "stage2" / "best_params.json")
    preds = pd.read_csv(args.out / "rf" / "stage3" / "predictions.csv")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    features = list(X.columns)

    model = rf_classifier(**params["rf_params"]).fit(X_tr.values, y_tr)
    explainer = shap.TreeExplainer(model)
    sv = class1(explainer.shap_values(X_te.values))
    base = np.ravel(explainer.expected_value)
    base = float(base[1] if base.size > 1 else base[0])

    imp = explain.importance_table(sv, features)
    gini = dict(zip(features, model.feature_importances_))
    imp["gini_importance"] = imp.feature.map(gini)
    imp.to_csv(out / "shap_importance.csv", index=False)

    explain.summary_plots(sv, X_te.values, features, NAME, out, max_display=18)
    dep = [f for f in DEPENDENCE_FEATURES if f in features]
    if dep:
        explain.dependence_grid(X_te.values, sv, features, dep, X_te.values[:, features.index(dep[0])],
                                NAME, out / "shap_dependence.png", ncols=len(dep),
                                xlabel_suffix="")

    norm = imp.assign(SHAP=imp.shap_mean_abs / imp.shap_mean_abs.sum(),
                      Gini=imp.gini_importance / imp.gini_importance.sum()).iloc[::-1]
    pos = np.arange(len(norm))
    plt.figure(figsize=(9, 7))
    plt.barh(pos - 0.2, norm.Gini, height=0.4, label="Gini (normalized)", color="#9dc3e6")
    plt.barh(pos + 0.2, norm.SHAP, height=0.4, label="Mean |SHAP| (normalized)", color="#1f4e79")
    plt.yticks(pos, norm.feature); plt.xlabel("Share of total importance")
    plt.title(f"Gini vs SHAP Importance - {NAME}"); plt.legend(); plt.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(out / "gini_vs_shap.png", dpi=plots.DPI); plt.close()

    rank_proba = model.predict_proba(X_te.values)[:, 1]
    cases = explain.pick_cases(preds.y_true.values, preds.pred_youden.values, rank_proba)
    for tag, i in cases.items():
        if i is None:
            print(f"No {tag} case in the test set.")
            continue
        exp = shap.Explanation(values=sv[i], base_values=base, data=X_te.values[i],
                               feature_names=features)
        explain.waterfall(exp, tag, NAME,
                          f"calibrated proba={preds.proba[i]:.3f} | actual={preds.y_true[i]}",
                          out / f"shap_waterfall_{tag}.png")


if __name__ == "__main__":
    main()
