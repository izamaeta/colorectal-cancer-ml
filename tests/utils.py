"""Helpers for running the pipeline scripts in tests."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("lr", "lasso", "rf")
STAGES = ("stage1_baseline", "stage2_tuning_calibration",
          "stage3_bootstrap_dca", "stage4_explainability")


def run_script(rel_path, *args):
    """Run a repo script in quick mode; fail the test on a non-zero exit."""
    env = {**os.environ, "CRC_QUICK": "1", "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, str(ROOT / rel_path), *map(str, args)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"{rel_path} failed:\n{r.stderr[-3000:]}"
    return r


def run_model(model, data, out, *extra):
    """Run the four stages of one model."""
    for stage in STAGES:
        run_script(f"models/{model}/{stage}.py", "--data", data, "--out", out, *extra)
