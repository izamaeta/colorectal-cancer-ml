"""Lasso (L1 logistic regression), stage 1: untuned baseline (C=1)."""
from crc import config, data, evaluate, plots
from crc.estimators import lasso_pipeline
from crc.io import save_json

from common import active_features, coef_colors, sorted_coefs

NAME = "Lasso"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lasso", "stage1")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 1 baseline", X_tr, X_te, y_tr, y_te)
    features = list(X.columns)

    model = lasso_pipeline(C=1.0)
    cv = evaluate.cv_summary(model, X_tr, y_tr)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    test = evaluate.test_report(y_te, proba, NAME, out)
    plots.calibration(y_te, {"Baseline": proba}, NAME, 5, out / "calibration.png",
                      title=f"Calibration - {NAME} (baseline)")

    coef = model.named_steps["lasso"].coef_[0]
    labels, values = sorted_coefs(coef, features)
    plots.barh(labels, values, coef_colors(values), "Coefficient (standardized features)",
               f"Coefficients - {NAME} (baseline, grey = zeroed)", out / "coefficients.png")
    save_json({"cv": cv, "test": test, "active_features": active_features(coef, features)},
              out / "summary.json")


if __name__ == "__main__":
    main()
