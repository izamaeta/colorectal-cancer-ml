"""Lasso helpers shared by its stages."""
import numpy as np

ZERO_TOL = 1e-10


def coef_colors(coef):
    return ["#bbbbbb" if abs(c) < ZERO_TOL else ("#d9534f" if c < 0 else "#5cb85c") for c in coef]


def active_features(coef, features):
    return [f for f, c in zip(features, coef) if abs(c) >= ZERO_TOL]


def sorted_coefs(coef, features):
    order = np.argsort(coef)
    return np.asarray(features)[order], coef[order]
