"""Utilitare partajate pentru modele econometrice: sezonalitate in-window, Ridge si transformari."""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_seasonal_effects(y_mom: pd.Series) -> np.ndarray:
    """Estimeaza efectele lunare centrate (12 luni) exclusiv pe seria de antrenament."""
    y = y_mom.dropna().astype(float)
    effects = np.zeros(12, dtype=float)
    if len(y) < 24:
        return effects
    overall = float(y.mean())
    month_means = y.groupby(y.index.month).mean()
    for m in range(1, 13):
        if m in month_means.index:
            effects[m - 1] = float(month_means.loc[m] - overall)
    return effects


def seasonal_series_for_index(index: pd.PeriodIndex, effects: np.ndarray) -> pd.Series:
    return pd.Series(effects[index.month.to_numpy() - 1], index=index, dtype=float)


def ridge_fit(
    X: np.ndarray, y: np.ndarray, alpha: float = 5.0, fit_intercept: bool = True
) -> tuple[float, np.ndarray]:
    """Regresie Ridge determinista cu penalizare doar pe coeficienti, nu pe intercept."""
    if fit_intercept:
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        xc = X - x_mean
        yc = y - y_mean
        p = X.shape[1]
        beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(p), xc.T @ yc)
        intercept = y_mean - float(x_mean @ beta)
        return intercept, beta
    p = X.shape[1]
    beta = np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ y)
    return 0.0, beta


def safe_dlog_pct(series: pd.Series) -> pd.Series:
    """Calculeaza 100 * ln(P_t / P_{t-1}) protejand impotriva valorilor <= 0."""
    s = pd.to_numeric(series, errors="coerce").clip(lower=1e-6)
    return 100.0 * np.log(s / s.shift(1))


def forecast_ar1_driver(
    series: pd.Series, fut_idx: pd.PeriodIndex, future_override: pd.Series | None = None
) -> pd.Series:
    """Proiecteaza un driver exogen prin AR(1) cu revenire la medie, folosind override-ul forward daca exista."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        out = pd.Series(0.0, index=fut_idx)
    else:
        mu = float(s.mean())
        if len(s) >= 12:
            yv = s.iloc[1:].to_numpy(dtype=float) - mu
            xv = s.iloc[:-1].to_numpy(dtype=float) - mu
            denom = float(np.dot(xv, xv))
            phi = float(np.clip(np.dot(xv, yv) / denom, -0.8, 0.92)) if denom > 1e-10 else 0.5
        else:
            phi = 0.5
        cur = float(s.iloc[-1])
        vals = []
        for _ in range(len(fut_idx)):
            cur = mu + phi * (cur - mu)
            vals.append(cur)
        out = pd.Series(vals, index=fut_idx, dtype=float)

    if future_override is not None:
        ov = pd.to_numeric(future_override, errors="coerce").reindex(fut_idx)
        mask = ov.notna()
        out.loc[mask] = ov.loc[mask]
    return out
