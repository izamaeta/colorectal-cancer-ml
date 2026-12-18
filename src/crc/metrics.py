"""Threshold selection and classification metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, roc_auc_score, roc_curve)

METRIC_NAMES = ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "AUC", "Brier"]


def youden(y_true, y_score):
    """Return (threshold, fpr, tpr, index) maximizing J = TPR - FPR."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    i = int(np.argmax(tpr - fpr))
    return float(thr[i]), fpr, tpr, i


def counts(y_true, y_pred):
    """Return (tn, fp, fn, tp)."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()


def metrics_at_threshold(y_true, y_score, threshold):
    """Metrics for y_score >= threshold; AUC/Brier are threshold-free."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = counts(y_true, y_pred)
    single_class = len(np.unique(y_true)) < 2
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": np.nan if single_class else roc_auc_score(y_true, y_score),
        "Brier": brier_score_loss(y_true, y_score),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def comparison_table(y_true, probas):
    """3 models x 2 thresholds table; returns (DataFrame, youden_by_model)."""
    rows, youden_by_model = [], {}
    for name, p in probas.items():
        thr = youden(y_true, p)[0]
        youden_by_model[name] = thr
        for label, t in (("0.5", 0.5), ("Youden", thr)):
            m = metrics_at_threshold(y_true, p, t)
            rows.append({"Model": name, "Threshold": label, "Threshold_value": t, **m})
    return pd.DataFrame(rows), youden_by_model
