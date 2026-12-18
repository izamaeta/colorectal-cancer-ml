"""End-to-end runs of every stage on synthetic data (CRC_QUICK=1)."""
import json

import pandas as pd
import pytest

from crc import config
from utils import MODELS, run_model, run_script

STAGE_DIRS = ("stage1", "stage2", "stage3", "stage4")


@pytest.fixture(scope="module")
def outputs(synthetic_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("outputs")
    for model in MODELS:
        run_model(model, synthetic_csv, out)
    run_script("models/compare/feature_importance.py", "--out", out)
    return out


@pytest.mark.parametrize("model", MODELS)
def test_model_stages(outputs, model):
    for stage in STAGE_DIRS:
        assert any((outputs / model / stage).glob("*.png")), f"{model}/{stage}: no figures"
    params = json.loads((outputs / model / "stage2" / "best_params.json").read_text())
    assert params["calibration_method_selected"] in {"none", "sigmoid", "isotonic"}
    ci = pd.read_csv(outputs / model / "stage3" / "bootstrap_ci.csv")
    assert {"CI_lower_95", "CI_upper_95"} <= set(ci.columns)


def test_comparison(outputs):
    assert any((outputs / "compare" / "feature_importance").glob("*.png"))


@pytest.mark.parametrize("model", MODELS)
def test_drop_treatment_run(model, synthetic_csv, tmp_path):
    run_model(model, synthetic_csv, tmp_path, "--drop-treatment")
    features = pd.read_csv(tmp_path / model / "stage4" / "shap_importance.csv")["feature"]
    assert not features.str.startswith(config.TREATMENT_PREFIX).any()
