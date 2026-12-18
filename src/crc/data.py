"""Dataset loading and the fixed stratified train/test split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_dataset(path, target=config.TARGET):
    """Load features X (DataFrame) and binary target y (ndarray)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the dataset under data/ or pass --data "
            "(see data/README.md; scripts/make_synthetic_data.py creates a dummy file)."
        )
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    y = df[target].astype(int).values
    X = df.drop(columns=[target])
    return X, y


def split(X, y):
    """Stratified 70/30 split shared by every model and stage."""
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            random_state=config.RANDOM_STATE, stratify=y)


def print_split(name, stage, X_train, X_test, y_train, y_test):
    print("=" * 70)
    print(f"{name} - {stage}")
    print("=" * 70)
    print(f"Train: {X_train.shape}, positives={int(y_train.sum())} | "
          f"Test: {X_test.shape}, positives={int(y_test.sum())}")
