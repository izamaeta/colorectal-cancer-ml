"""Experiment constants, CLI arguments and output directories."""
import argparse
import os
from pathlib import Path

TARGET = "TÜMÖR"
TREATMENT_PREFIX = "TEDAVİ_"
RANDOM_STATE = 42
TEST_SIZE = 0.30
N_SPLITS_CV = 5
QUICK = os.environ.get("CRC_QUICK") == "1"  # smoke-test mode: fewer resamples, small RF grid
N_BOOTSTRAP = 50 if QUICK else 1000
DCA_THRESHOLDS = (0.01, 0.51, 0.01)

DEFAULT_DATA = Path("data/standartize_veri.xlsx")
DEFAULT_OUT = Path("outputs")


def build_parser(description):
    """Return a parser with the shared --data, --out and --drop-treatment arguments."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA,
                   help="Dataset path (.xlsx or .csv).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help="Root output directory.")
    p.add_argument("--drop-treatment", action="store_true",
                   help="Remove the TEDAVİ_* treatment columns before training.")
    return p


def stage_dir(out_root, model, stage):
    """Create and return outputs/<model>/<stage>."""
    d = Path(out_root) / model / stage
    d.mkdir(parents=True, exist_ok=True)
    return d
