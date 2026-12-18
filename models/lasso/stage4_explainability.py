"""Lasso, stage 4: active coefficients and SHAP explanations."""
import pandas as pd
import shap

from crc import config, data, explain, plots
from crc.estimators import calibrated, lasso_pipeline
from crc.io import load_json
from crc.metrics import youden

from common import active_features

NAME = "Lasso"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lasso", "stage4")
    params = load_json(args.out / "lasso" / "stage2" / "best_params.json")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    features = list(X.columns)

    model = lasso_pipeline(C=params["best_C"]).fit(X_tr, y_tr)
    coef = model.named_steps["lasso"].coef_[0]
    active = active_features(coef, features)
    zeroed = [f for f in features if f not in active]
    pd.DataFrame({"feature": zeroed}).to_csv(out / "zeroed_features.csv", index=False)

    act = sorted(((c, f) for f, c in zip(features, coef) if f in active))
    plots.barh([f for _, f in act], [c for c, _ in act],
               ["#d9534f" if c < 0 else "#5cb85c" for c, _ in act],
               "Coefficient (standardized features)",
               f"Active Coefficients - {NAME} (C={params['best_C']}, "
               f"{len(active)}/{len(features)} features)", out / "active_coefficients.png",
               figsize=(8, 4.5))

    explainer, sv, X_te_s = explain.linear_shap(model, "lasso", X_tr, X_te)
    explain.importance_table(sv, features).to_csv(out / "shap_importance.csv", index=False)
    explain.summary_plots(sv, X_te_s, features, NAME, out, max_display=10)

    cal = calibrated(lasso_pipeline(C=params["best_C"]),
                     params["calibration_method_selected"]).fit(X_tr, y_tr)
    proba = cal.predict_proba(X_te)[:, 1]
    thr = youden(y_te, proba)[0]
    if active:
        explain.dependence_grid(X_te_s, sv, features, active[:5], proba, NAME,
                                out / "shap_dependence.png")

    cases = explain.pick_cases(y_te, (proba >= thr).astype(int), proba)
    base = float(explainer.expected_value)
    for tag, i in cases.items():
        if i is None:
            print(f"No {tag} case in the test set.")
            continue
        exp = shap.Explanation(values=sv[i], base_values=base, data=X_te_s[i],
                               feature_names=features)
        explain.waterfall(exp, tag, NAME,
                          f"calibrated proba={proba[i]:.3f} | Youden={thr:.3f} | actual={y_te[i]}",
                          out / f"shap_waterfall_{tag}.png")


if __name__ == "__main__":
    main()
