"""Model factories used across stages."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def lr_pipeline(C=1.0):
    """StandardScaler + L2 logistic regression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, solver="lbfgs", class_weight="balanced",
                                  max_iter=2000, random_state=RANDOM_STATE)),
    ])


def lasso_pipeline(C=1.0):
    """StandardScaler + L1 logistic regression (liblinear)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                     class_weight="balanced",
                                     random_state=RANDOM_STATE, max_iter=5000)),
    ])


def rf_classifier(**params):
    """Balanced random forest with fixed seed."""
    return RandomForestClassifier(**params, class_weight="balanced",
                                  random_state=RANDOM_STATE, n_jobs=-1)


def calibrated(estimator, method, cv=5):
    """Wrap estimator in CalibratedClassifierCV; method 'none' returns it unchanged."""
    if method == "none":
        return estimator
    return CalibratedClassifierCV(estimator, method=method, cv=cv)
