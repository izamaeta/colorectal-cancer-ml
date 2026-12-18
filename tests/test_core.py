"""Unit tests for data handling, metrics and statistics."""
import numpy as np
import pytest

from crc import config, data, metrics, stats


def test_split_is_stratified(synthetic_csv):
    X, y = data.load_dataset(synthetic_csv)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    assert len(X_te) == round(len(X) * config.TEST_SIZE)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


def test_drop_treatment(synthetic_csv):
    X, _ = data.load_dataset(synthetic_csv)
    X_dt, _ = data.load_dataset(synthetic_csv, drop_treatment=True)
    treat = [c for c in X.columns if c.startswith(config.TREATMENT_PREFIX)]
    assert treat
    assert list(X_dt.columns) == [c for c in X.columns if c not in treat]


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        data.load_dataset(tmp_path / "missing.xlsx")


def test_youden_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    thr, *_ = metrics.youden(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    m = metrics.metrics_at_threshold(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]), thr)
    assert m["Sensitivity"] == 1 and m["Specificity"] == 1


@pytest.mark.parametrize("k,n", [(0, 11), (10, 11), (11, 11), (40, 69)])
def test_wilson_ci_bounds(k, n):
    lo, hi = stats.wilson_ci(k, n)
    assert 0 <= lo <= k / n <= hi <= 1


def test_stratified_bootstrap_keeps_class_counts():
    y = np.array([0] * 20 + [1] * 5)
    for idx in stats.bootstrap_indices(y, n_iter=20, scheme="stratified"):
        assert y[idx].sum() == 5 and len(idx) == len(y)


@pytest.mark.parametrize("scheme", ["randint", "generator"])
def test_bootstrap_skips_single_class(scheme):
    y = np.array([0] * 30 + [1])
    for idx in stats.bootstrap_indices(y, n_iter=50, scheme=scheme):
        assert len(np.unique(y[idx])) == 2


def test_dca_references():
    y = np.array([0, 0, 0, 1])
    df = stats.dca(y, np.array([0.1, 0.2, 0.3, 0.9]), thresholds=[0.5])
    assert df.NB_Treat_None.iloc[0] == 0
    assert df.NB_Treat_All.iloc[0] == pytest.approx(0.25 - 0.75)
    assert df.NB_Model.iloc[0] == pytest.approx(0.25)
