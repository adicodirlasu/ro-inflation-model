"""Teste statistice formale de evaluare a prognozelor: DM-HLN, GW, MZ, PT, MCS si PIT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2, kstest, norm
from scipy.stats import t as student_t

from inflation_ro.evaluation.metrics import gaussian_crps, gaussian_lps


@dataclass
class DMTestResult:
    stat: float
    p_value: float
    mean_loss_diff: float
    n_obs: int


@dataclass
class GWTestResult:
    wald_stat: float
    p_value: float
    df: int
    n_obs: int


@dataclass
class MZTestResult:
    alpha: float
    beta: float
    wald_stat: float
    p_value: float
    r2: float
    n_obs: int


@dataclass
class PTTestResult:
    stat: float
    p_value: float
    hit_rate: float
    n_obs: int


@dataclass
class MCSResult:
    included_models: List[str]
    pvalues: Dict[str, float]
    elimination_order: List[str]
    alpha: float


@dataclass
class PITResult:
    mean_pit: float
    std_pit: float
    ks_stat: float
    ks_pvalue: float
    crps: float
    lps: float
    n_obs: int


def newey_west_long_run_var(d: np.ndarray, max_lag: int) -> float:
    """Estimator Newey-West HAC (kernel Bartlett, lag h-1) pentru varianta pe termen lung."""
    arr = np.asarray(d, dtype=float)
    n = len(arr)
    if n < 2:
        return 1e-8
    dc = arr - np.mean(arr)
    gamma0 = float(np.dot(dc, dc) / n)
    lr_var = gamma0
    L = max(0, min(int(max_lag), n - 2))
    for k in range(1, L + 1):
        w = 1.0 - k / float(L + 1)
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / n)
        lr_var += 2.0 * w * gamma_k
    return max(lr_var, 1e-10)


def _compute_loss(y_true: np.ndarray, y_pred: np.ndarray, loss: str) -> np.ndarray:
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    if loss == "ae":
        return np.abs(e)
    return e**2


def diebold_mariano_hln(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    horizon: int,
    loss: str = "se",
) -> DMTestResult:
    """
    Testul Diebold-Mariano (1995) cu corecția Harvey-Leybourne-Newbold (1997)
    pentru esantioane finite si HAC lag = horizon - 1.
    d_t = L(e_1) - L(e_2): stat < 0 indica modelul 1 superior modelului 2.
    """
    l1 = _compute_loss(y_true, y_pred_1, loss)
    l2 = _compute_loss(y_true, y_pred_2, loss)
    d = l1 - l2
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return DMTestResult(stat=float("nan"), p_value=1.0, mean_loss_diff=float("nan"), n_obs=n)

    mean_d = float(np.mean(d))
    lr_var = newey_west_long_run_var(d, max_lag=max(horizon - 1, 0))
    dm_raw = mean_d / np.sqrt(lr_var / n)

    h_eff = max(int(horizon), 1)
    hln_num = n + 1 - 2 * h_eff + (h_eff * (h_eff - 1)) / float(n)
    hln_factor = np.sqrt(max(hln_num, 1.0) / float(n))
    stat = float(dm_raw * hln_factor)
    p_val = float(2.0 * student_t.sf(abs(stat), df=n - 1))
    return DMTestResult(stat=stat, p_value=p_val, mean_loss_diff=mean_d, n_obs=n)


def giacomini_white_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    horizon: int,
    instruments: Optional[np.ndarray] = None,
    loss: str = "se",
) -> GWTestResult:
    """
    Testul Giacomini-White (2006) de Abilitate Predictiva Conditionala (CPA):
    H0: E[h_t * Delta L_{t+h}] = 0, cu instrumentele implicite h_t = [1, Delta L_t].
    """
    d = _compute_loss(y_true, y_pred_1, loss) - _compute_loss(y_true, y_pred_2, loss)
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return GWTestResult(wald_stat=float("nan"), p_value=1.0, df=2, n_obs=len(d))

    if instruments is None:
        Z = np.column_stack([np.ones(len(d) - 1), d[:-1]])
        d_dep = d[1:]
    else:
        Z = np.asarray(instruments, dtype=float)
        d_dep = d
    n, q = Z.shape
    M = Z * d_dep[:, None]
    m_bar = np.mean(M, axis=0)

    # Estimam matricea de covarianta HAC (Newey-West) pentru vectorul M
    L = max(0, min(int(horizon) - 1, n - 2))
    S_hat = (M.T @ M) / float(n)
    for k in range(1, L + 1):
        w = 1.0 - k / float(L + 1)
        Gk = (M[k:].T @ M[:-k]) / float(n)
        S_hat += w * (Gk + Gk.T)
    S_hat = 0.5 * (S_hat + S_hat.T) + 1e-8 * np.eye(q)

    wald = float(n * (m_bar @ np.linalg.solve(S_hat, m_bar)))
    p_val = float(chi2.sf(max(wald, 0.0), df=q))
    return GWTestResult(wald_stat=wald, p_value=p_val, df=q, n_obs=n)


def mincer_zarnowitz_test(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> MZTestResult:
    """
    Regresie Mincer-Zarnowitz: y_t = alpha + beta * y_hat_t + e_t cu erori standard HAC.
    Testeaza ipoteza comuna H0: (alpha = 0, beta = 1).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    n = len(yt)
    if n < 8 or float(np.std(yp)) < 1e-8:
        return MZTestResult(
            alpha=float("nan"), beta=float("nan"), wald_stat=float("nan"), p_value=1.0, r2=0.0, n_obs=n
        )

    X = np.column_stack([np.ones(n), yp])
    theta = np.linalg.lstsq(X, yt, rcond=None)[0]
    resid = yt - X @ theta
    tss = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(resid**2) / max(tss, 1e-12))

    # Covarianta HAC sandwich (X'X)^-1 Omega (X'X)^-1
    M = X * resid[:, None]
    L = max(0, min(int(horizon) - 1, n - 2))
    Omega = M.T @ M
    for k in range(1, L + 1):
        w = 1.0 - k / float(L + 1)
        Gk = M[k:].T @ M[:-k]
        Omega += w * (Gk + Gk.T)
    XtX_inv = np.linalg.inv(X.T @ X + 1e-8 * np.eye(2))
    V_theta = XtX_inv @ Omega @ XtX_inv + 1e-8 * np.eye(2)

    diff = theta - np.array([0.0, 1.0])
    wald = float(diff @ np.linalg.solve(V_theta, diff))
    p_val = float(chi2.sf(max(wald, 0.0), df=2))
    return MZTestResult(
        alpha=float(theta[0]),
        beta=float(theta[1]),
        wald_stat=wald,
        p_value=p_val,
        r2=r2,
        n_obs=n,
    )


def pesaran_timmermann_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_origin: np.ndarray,
) -> PTTestResult:
    """Testul Pesaran-Timmermann (1992) de acuratete directionala fata de nivelurile origin."""
    dy = np.asarray(y_true, dtype=float) - np.asarray(y_origin, dtype=float)
    df_p = np.asarray(y_pred, dtype=float) - np.asarray(y_origin, dtype=float)
    mask = np.isfinite(dy) & np.isfinite(df_p)
    dy, df_p = dy[mask], df_p[mask]
    n = len(dy)
    if n < 8:
        return PTTestResult(stat=float("nan"), p_value=1.0, hit_rate=float("nan"), n_obs=n)

    Iy = (dy > 0).astype(float)
    Ix = (df_p > 0).astype(float)
    p_hat = float(np.mean(Iy == Ix))
    py = float(np.mean(Iy))
    px = float(np.mean(Ix))
    p_star = py * px + (1.0 - py) * (1.0 - px)

    var_p = (p_star * (1.0 - p_star)) / float(n)
    w_x = (2.0 * px - 1.0) ** 2
    w_y = (2.0 * py - 1.0) ** 2
    var_p_star = (
        w_x * py * (1.0 - py) / float(n)
        + w_y * px * (1.0 - px) / float(n)
        + 4.0 * py * (1.0 - py) * px * (1.0 - px) / float(n**2)
    )
    denom = np.sqrt(max(var_p - var_p_star, 1e-10))
    stat = float((p_hat - p_star) / denom)
    p_val = float(norm.sf(stat))  # one-sided: abilitate directionala > sansa
    return PTTestResult(stat=stat, p_value=p_val, hit_rate=p_hat, n_obs=n)


def model_confidence_set(
    loss_matrix: pd.DataFrame,
    alpha: float = 0.10,
    block_length: Optional[int] = None,
    n_boot: int = 800,
    seed: int = 42,
) -> MCSResult:
    """
    Model Confidence Set — MCS (Hansen, Lunde & Nason, 2011) cu Moving Block Bootstrap
    si statistica T_R (range / max pairwise t-stat).
    """
    df = loss_matrix.dropna().copy()
    models = list(df.columns)
    if df.empty or len(models) <= 1:
        return MCSResult(
            included_models=models, pvalues={m: 1.0 for m in models}, elimination_order=[], alpha=alpha
        )

    L_mat = df.to_numpy(dtype=float)
    n_obs, m_total = L_mat.shape
    b_len = block_length or max(2, min(12, int(round(n_obs ** (1.0 / 3.0)))))
    rng = np.random.default_rng(seed)

    # Pre-generam indicii Moving Block Bootstrap pentru consistenta si viteza
    n_blocks = int(np.ceil(n_obs / float(b_len)))
    starts = rng.integers(0, max(n_obs - b_len + 1, 1), size=(n_boot, n_blocks))
    offsets = np.arange(b_len)[None, None, :]
    boot_idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n_obs]

    active = list(range(m_total))
    elim_order: List[str] = []
    pvals: Dict[str, float] = {}
    running_p = 0.0

    while len(active) > 1:
        La = L_mat[:, active]
        m_act = len(active)
        # Diferente perechi d_{ij,t} = L_{i,t} - L_{j,t} -> forma (n_obs, m_act, m_act)
        d_pair = La[:, :, None] - La[:, None, :]
        d_bar = d_pair.mean(axis=0)

        # Bootstrap pe aceleasi blocuri pentru matricea d_pair
        L_boot = L_mat[boot_idx][:, :, active]  # (n_boot, n_obs, m_act)
        d_boot_bar = L_boot.mean(axis=1)  # (n_boot, m_act)
        d_boot_pair = d_boot_bar[:, :, None] - d_boot_bar[:, None, :] - d_bar[None, :, :]

        sd_pair = np.maximum(np.std(d_boot_pair, axis=0, ddof=1), 1e-8)
        t_obs = d_bar / sd_pair
        t_boot = d_boot_pair / sd_pair[None, :, :]

        off = ~np.eye(m_act, dtype=bool)
        tr_obs = float(np.max(np.abs(t_obs[off])))
        tr_boot = np.max(np.abs(t_boot[:, off]), axis=1)
        p_raw = float(np.mean(tr_boot >= tr_obs))

        running_p = max(running_p, p_raw)
        # Modelul candidat pentru eliminare are media t-statistica maxima vs ceilalti
        t_i = np.sum(t_obs, axis=1) / float(m_act - 1)
        worst_pos = int(np.argmax(t_i))
        worst_model = models[active[worst_pos]]

        pvals[worst_model] = min(running_p, 1.0)
        elim_order.append(worst_model)
        active.pop(worst_pos)

    last_model = models[active[0]]
    pvals[last_model] = 1.0
    included = [m for m in models if pvals.get(m, 0.0) >= alpha]
    if not included:
        included = [last_model]
    return MCSResult(included_models=included, pvalues=pvals, elimination_order=elim_order, alpha=alpha)


def pit_calibration_diagnostics(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    n_bins: int = 10,
) -> PITResult:
    """Calculeaza PIT (Probability Integral Transform), testul KS de uniformitate, CRPS si LPS."""
    yt = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-4)
    mask = np.isfinite(yt) & np.isfinite(m) & np.isfinite(s)
    yt, m, s = yt[mask], m[mask], s[mask]
    n = len(yt)
    if n < 5:
        return PITResult(
            mean_pit=float("nan"),
            std_pit=float("nan"),
            ks_stat=float("nan"),
            ks_pvalue=1.0,
            crps=float("nan"),
            lps=float("nan"),
            n_obs=n,
        )

    pits = norm.cdf((yt - m) / s)
    ks_res = kstest(pits, "uniform")
    _ = n_bins
    return PITResult(
        mean_pit=float(np.mean(pits)),
        std_pit=float(np.std(pits, ddof=1)),
        ks_stat=float(ks_res.statistic),
        ks_pvalue=float(ks_res.pvalue),
        crps=gaussian_crps(yt, m, s),
        lps=gaussian_lps(yt, m, s),
        n_obs=n,
    )
