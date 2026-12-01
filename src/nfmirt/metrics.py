"""Simulation parameter recovery and empirical probability metrics."""

import numpy as np
from scipy.stats import rankdata


def parameter_metrics(truth: np.ndarray, estimate: np.ndarray) -> dict:
    truth, estimate = np.asarray(truth), np.asarray(estimate)
    if truth.shape != estimate.shape or not np.isfinite(truth).all() or not np.isfinite(estimate).all():
        raise ValueError("Parameter tables must have equal shapes and finite entries")
    difference = estimate - truth
    return {"rmse": float(np.sqrt(np.mean(difference**2))), "bias": float(np.mean(difference))}


def prediction_metrics(observed: np.ndarray, probability: np.ndarray) -> dict:
    observed, probability = np.asarray(observed), np.asarray(probability, dtype=float)
    if (observed.ndim != 1 or observed.shape != probability.shape
            or not np.isin(observed, [0, 1]).all() or not np.isfinite(probability).all()):
        raise ValueError("Invalid observed responses or predicted probabilities")
    probability = np.clip(probability, 1e-7, 1 - 1e-7)
    positive, negative = int(observed.sum()), int(len(observed) - observed.sum())
    if min(positive, negative) == 0:
        raise ValueError("Both response classes are required")
    ranks = rankdata(probability, method="average")
    auc = (ranks[observed == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)
    return {"RMSE": float(np.sqrt(np.mean((observed - probability)**2))),
            "ACC": float(np.mean((probability >= 0.5) == observed)), "AUC": float(auc)}
