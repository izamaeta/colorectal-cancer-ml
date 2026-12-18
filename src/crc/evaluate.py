"""Stage-level evaluation routines shared by the three models."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import plots, stats
from .config import N_BOOTSTRAP, N_SPLITS_CV, RANDOM_STATE
from .io import save_json
from .metrics import METRIC_NAMES, metrics_at_threshold, youden

CV_SCORING = {
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "accuracy": "accuracy",
    "neg_brier": "neg_brier_score",
}


def skf():
    return StratifiedKFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)


def cv_summary(estimator, X, y):
    """5-fold stratified CV on the training set; train and validation means/stds."""
    res = cross_validate(estimator, X, y, cv=skf(), scoring=CV_SCORING, return_train_score=True)
    out = {}
    for k in CV_SCORING:
        for split in ("train", "test"):
            v = res[f"{split}_{k}"]
            if k == "neg_brier":
                v = -v
            key = k.replace("neg_", "")
            out[f"{split}_{key}_mean"] = float(v.mean())
            out[f"{split}_{key}_std"] = float(v.std())
    out["auc_gap"] = out["train_roc_auc_mean"] - out["test_roc_auc_mean"]
    return out


def test_report(y, proba, name, out_dir, suffix=""):
    """Test metrics at 0.5 and Youden, plus confusion and ROC figures."""
    thr = youden(y, proba)[0]
    m05 = metrics_at_threshold(y, proba, 0.5)
    my = metrics_at_threshold(y, proba, thr)
    plots.confusion_pair(m05, my, ("Threshold = 0.50", f"Youden threshold = {thr:.3f}"),
                         f"Confusion Matrix - {name}", out_dir / f"confusion{suffix}.png")
    plots.roc(y, proba, name, thr, out_dir / f"roc{suffix}.png")
    table = pd.DataFrame([{"Threshold": "0.5", "Threshold_value": 0.5, **m05},
                          {"Threshold": "Youden", "Threshold_value": thr, **my}])
    table.to_csv(out_dir / f"test_metrics{suffix}.csv", index=False)
    print(table[["Threshold", "Threshold_value"] + METRIC_NAMES].round(3).to_string(index=False))
    return {"youden_threshold": thr, "threshold_0.5": m05, "threshold_youden": my}


def final_evaluation(y, proba, name, out_dir, scheme, extra_meta=None):
    """Bootstrap CIs, Wilson CIs, ROC band and decision curve on the test set."""
    thr = youden(y, proba)[0]
    thresholds = {"0.5": 0.5, "Youden": thr}
    boot = stats.bootstrap_metrics(y, proba, thresholds, scheme)
    ci = pd.concat([stats.ci_summary(boot[k], metrics_at_threshold(y, proba, t), k)
                    for k, t in thresholds.items()], ignore_index=True)
    ci.to_csv(out_dir / "bootstrap_ci.csv", index=False)
    print(ci[["Metric", "threshold", "Point_estimate", "CI_lower_95", "CI_upper_95",
              "warning"]].round(3).to_string(index=False))

    m = metrics_at_threshold(y, proba, thr)
    wilson = {
        "threshold": thr,
        "sensitivity": {"k": m["TP"], "n": m["TP"] + m["FN"],
                        "ci": stats.wilson_ci(m["TP"], m["TP"] + m["FN"])},
        "specificity": {"k": m["TN"], "n": m["TN"] + m["FP"],
                        "ci": stats.wilson_ci(m["TN"], m["TN"] + m["FP"])},
    }
    save_json(wilson, out_dir / "wilson_ci.json")

    plots.bootstrap_hists(boot, "0.5", "Youden", name, out_dir / "bootstrap_distributions.png")
    band = stats.roc_band(y, proba, scheme)
    plots.roc_with_band(y, proba, band, thr, name, N_BOOTSTRAP, out_dir / "roc_with_ci.png")

    dca_df = stats.dca(y, proba)
    dca_df.to_csv(out_dir / "decision_curve.csv", index=False)
    plots.decision_curve(dca_df, thr, name, out_dir / "decision_curve.png")
    lo, hi = stats.dca_beneficial_range(dca_df)

    pd.DataFrame({"y_true": y, "proba": proba,
                  "pred_youden": (proba >= thr).astype(int)}).to_csv(
        out_dir / "predictions.csv", index=False)
    meta = {"model": name, "youden_threshold": thr, "bootstrap_scheme": scheme,
            "n_bootstrap": N_BOOTSTRAP,
            "n_valid_bootstrap": {k: int(v["AUC"].notna().sum()) for k, v in boot.items()},
            "dca_beneficial_range": [lo, hi], **(extra_meta or {})}
    save_json(meta, out_dir / "summary.json")
    return meta


def calibration_candidates(base, X_train, y_train, X_test, y_test, cv, make_calibrated):
    """Fit uncalibrated, sigmoid and isotonic variants; return probas and the min-Brier method."""
    from sklearn.base import clone
    from sklearn.metrics import brier_score_loss

    fitted, probas = {}, {}
    for method in ("none", "sigmoid", "isotonic"):
        est = clone(base) if method == "none" else make_calibrated(clone(base), method, cv)
        est.fit(X_train, y_train)
        fitted[method] = est
        probas[method] = est.predict_proba(X_test)[:, 1]
    briers = {k: float(brier_score_loss(y_test, p)) for k, p in probas.items()}
    best = min(briers, key=briers.get)
    return fitted, probas, briers, best


def proba_labels(probas):
    names = {"none": "Uncalibrated", "sigmoid": "Sigmoid (Platt)", "isotonic": "Isotonic"}
    return {names[k]: v for k, v in probas.items()}


def as_array(X):
    return X.values if hasattr(X, "values") else np.asarray(X)
