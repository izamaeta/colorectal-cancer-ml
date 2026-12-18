"""Shared fixtures."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_synthetic_data import make  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_df():
    return make(n=200, prevalence=0.15, seed=0)


@pytest.fixture(scope="session")
def synthetic_csv(synthetic_df, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "synthetic.csv"
    synthetic_df.to_csv(path, index=False)
    return path
