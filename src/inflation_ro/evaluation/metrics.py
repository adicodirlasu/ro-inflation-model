"""Metrici de acuratete punctuala si de calibrare a densitatii."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(err**2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(err)))


def mean_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.mean(err))


def relative_rmse(y_true: np.ndarray, y_pred: np.ndarray, y_bench: np.ndarray) -> float:
    denom = rmse(y_true, y_bench)
    if denom <= 1e-12:
        return float("nan")
    return float(rmse(y_true, y_pred) / denom)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, y_origin: np.ndarray) -> float:
    """Procentul in care semnul variatiei fata de origin (y_{t+h} - y_t) coincide cu cel prognozat."""
    actual_dir = np.sign(np.asarray(y_true, dtype=float) - np.asarray(y_origin, dtype=float))
    pred_dir = np.sign(np.asarray(y_pred, dtype=float) - np.asarray(y_origin, dtype=float))
    return float(np.mean(actual_dir == pred_dir))


def gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Formula exacta CRPS pentru o distributie predictiva Gaussiana N(mu, sigma^2)."""
    y = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    z = (y - m) / s
    crps_vals = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps_vals))


def gaussian_lps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Log Predictive Score mediu (valori mai mari = densitate mai buna)."""
    y = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    return float(np.mean(norm.logpdf(y, loc=m, scale=s)))


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    u = np.asarray(y_true, dtype=float) - np.asarray(q_pred, dtype=float)
    return float(np.mean(np.maximum(tau * u, (tau - 1.0) * u)))
