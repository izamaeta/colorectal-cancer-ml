"""Logistic regression, stage 4: SHAP explanations of the uncalibrated model."""
import shap

from crc import config, data, explain
from crc.estimators import lr_pipeline
from crc.io import load_json

NAME = "Logistic Regression"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lr", "stage4")
    params = load_json(args.out / "lr" / "stage2" / "best_params.json")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    features = list(X.columns)

    model = lr_pipeline(C=params["best_C"]).fit(X_tr, y_tr)
    explainer, sv, X_te_s = explain.linear_shap(model, "lr", X_tr, X_te)

    imp = explain.importance_table(sv, features)
    coef = dict(zip(features, model.named_steps["lr"].coef_[0]))
    imp["lr_coefficient"] = imp.feature.map(coef)
    imp.to_csv(out / "shap_importance.csv", index=False)
    print(imp.round(4).to_string(index=False))

    explain.summary_plots(sv, X_te_s, features, NAME, out, max_display=18)

    proba = model.predict_proba(X_te)[:, 1]
    cases = explain.pick_cases(y_te, (proba >= 0.5).astype(int), proba, fallback=True)
    base = float(explainer.expected_value)
    for tag, i in cases.items():
        if i is None:
            print(f"No {tag} case in the test set.")
            continue
        exp = shap.Explanation(values=sv[i], base_values=base, data=X_te_s[i],
                               feature_names=features)
        explain.waterfall(exp, tag, NAME, f"proba={proba[i]:.3f} | actual={y_te[i]}",
                          out / f"shap_waterfall_{tag}.png")


if __name__ == "__main__":
    main()
