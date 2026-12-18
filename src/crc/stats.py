"""Bootstrap confidence intervals, Wilson interval and decision curve analysis."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_curve

from .config import DCA_THRESHOLDS, N_BOOTSTRAP, RANDOM_STATE
from .metrics import METRIC_NAMES, metrics_at_threshold


def bootstrap_indices(y, n_iter=N_BOOTSTRAP, seed=RANDOM_STATE, scheme="randint"):
    """Yield resample indices of the test set.

    scheme: 'randint' (RandomState.randint), 'generator' (default_rng.choice) or
    'stratified' (positives and negatives resampled separately).
    Single-class resamples are skipped for the non-stratified schemes.
    """
    n = len(y)
    if scheme == "stratified":
        rng = np.random.RandomState(seed)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        for _ in range(n_iter):
            yield np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                                  rng.choice(neg, size=len(neg), replace=True)])
        return
    rng = np.random.RandomState(seed) if scheme == "randint" else np.random.default_rng(seed)
    for _ in range(n_iter):
        idx = rng.randint(0, n, size=n) if scheme == "randint" else rng.choice(n, size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        yield idx


def bootstrap_metrics(y, proba, thresholds, scheme):
    """Return {label: DataFrame of per-iteration metrics} for each threshold."""
    rows = {label: [] for label in thresholds}
    for idx in bootstrap_indices(y, scheme=scheme):
        for label, t in thresholds.items():
            rows[label].append(metrics_at_threshold(y[idx], proba[idx], t))
    return {label: pd.DataFrame(r)[METRIC_NAMES] for label, r in rows.items()}


def ci_summary(df_boot, point, label):
    """Percentile 95% CI per metric; flags collapsed distributions (<10 valid draws)."""
    out = []
    for col in METRIC_NAMES:
        vals = df_boot[col].dropna().values
        row = {"Metric": col, "threshold": label, "Point_estimate": float(point[col]),
               "n_valid_iterations": len(vals)}
        if len(vals) < 10:
            row.update(CI_lower_95=np.nan, CI_upper_95=np.nan, Bootstrap_mean=np.nan,
                       Bootstrap_std=np.nan, warning="BOOTSTRAP COLLAPSED")
        else:
            row.update(CI_lower_95=float(np.percentile(vals, 2.5)),
                       CI_upper_95=float(np.percentile(vals, 97.5)),
                       Bootstrap_mean=float(vals.mean()), Bootstrap_std=float(vals.std()),
                       warning="")
        out.append(row)
    return pd.DataFrame(out)


def wilson_ci(k, n, alpha=0.05):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def roc_band(y, proba, scheme, grid_points=100):
    """Pointwise 2.5/97.5 percentile TPR band over a common FPR grid."""
    fpr_grid = np.linspace(0, 1, grid_points)
    tprs = []
    for idx in bootstrap_indices(y, scheme=scheme):
        f, t, _ = roc_curve(y[idx], proba[idx])
        interp = np.interp(fpr_grid, f, t)
        interp[0] = 0.0
        tprs.append(interp)
    tprs = np.array(tprs)
    return fpr_grid, np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)


def dca(y, proba, thresholds=None):
    """Net benefit of model, treat-all and treat-none over threshold probabilities."""
    pts = np.arange(*DCA_THRESHOLDS) if thresholds is None else np.asarray(thresholds)
    n = len(y)
    prevalence = y.sum() / n
    nb_model, nb_all = [], []
    for pt in pts:
        pred = proba >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        odds = pt / (1 - pt)
        nb_model.append(tp / n - fp / n * odds)
        nb_all.append(prevalence - (1 - prevalence) * odds)
    return pd.DataFrame({"Threshold": pts, "NB_Model": nb_model,
                         "NB_Treat_All": nb_all, "NB_Treat_None": 0.0})


def dca_beneficial_range(dca_df):
    """(pt_min, pt_max) where the model beats both treat-all and treat-none."""
    mask = (dca_df.NB_Model > dca_df.NB_Treat_All) & (dca_df.NB_Model > dca_df.NB_Treat_None)
    if not mask.any():
        return None, None
    pts = dca_df.Threshold[mask]
    return float(pts.min()), float(pts.max())
