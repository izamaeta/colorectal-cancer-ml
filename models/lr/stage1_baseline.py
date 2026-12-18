"""Logistic regression, stage 1: untuned baseline (C=1)."""
import numpy as np

from crc import config, data, evaluate, plots
from crc.estimators import lr_pipeline
from crc.io import save_json

NAME = "Logistic Regression"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lr", "stage1")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 1 baseline", X_tr, X_te, y_tr, y_te)

    model = lr_pipeline(C=1.0)
    cv = evaluate.cv_summary(model, X_tr, y_tr)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    test = evaluate.test_report(y_te, proba, NAME, out)
    plots.calibration(y_te, {"Baseline": proba}, NAME, 10, out / "calibration.png",
                      title=f"Calibration - {NAME} (baseline)")

    coef = model.named_steps["lr"].coef_[0]
    order = np.argsort(coef)
    plots.barh(X.columns[order], coef[order],
               ["#d62728" if c > 0 else "#1f77b4" for c in coef[order]],
               "Coefficient (standardized features)", f"Coefficients - {NAME} (baseline)",
               out / "coefficients.png")
    save_json({"cv": cv, "test": test}, out / "summary.json")


if __name__ == "__main__":
    main()
