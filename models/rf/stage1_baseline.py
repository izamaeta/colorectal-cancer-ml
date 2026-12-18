"""Random forest, stage 1: untuned baseline (500 trees)."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from crc import config, data, evaluate, plots
from crc.estimators import rf_classifier
from crc.io import save_json

NAME = "Random Forest"
BASE_PARAMS = {"n_estimators": 500, "max_features": "sqrt", "oob_score": True}


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "rf", "stage1")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 1 baseline", X_tr, X_te, y_tr, y_te)

    model = rf_classifier(**BASE_PARAMS)
    cv = evaluate.cv_summary(model, X_tr.values, y_tr)
    oof = cross_val_predict(model, X_tr.values, y_tr, cv=evaluate.skf(),
                            method="predict_proba")[:, 1]
    cv["oof_auc"] = float(roc_auc_score(y_tr, oof))

    model.fit(X_tr.values, y_tr)
    cv["oob_score"] = float(model.oob_score_)
    proba = model.predict_proba(X_te.values)[:, 1]
    test = evaluate.test_report(y_te, proba, NAME, out)
    plots.calibration(y_te, {"Baseline": proba}, NAME, 5, out / "calibration.png",
                      title=f"Calibration - {NAME} (baseline)")

    imp = model.feature_importances_
    order = np.argsort(imp)
    plots.barh(X.columns[order], imp[order],
               ["#1f4e79" if v > 0.05 else "#9dc3e6" for v in imp[order]],
               "Gini importance", f"Feature Importance - {NAME} (baseline)",
               out / "gini_importance.png")
    save_json({"cv": cv, "test": test}, out / "summary.json")


if __name__ == "__main__":
    main()
