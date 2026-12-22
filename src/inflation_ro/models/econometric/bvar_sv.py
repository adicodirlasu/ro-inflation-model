"""Large BVAR cu Minnesota/GLP Prior, Lenza-Primiceri (2022) si Conditional Forecasting Waggoner-Zha (1999)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    safe_dlog_pct,
    seasonal_series_for_index,
)

SHOCK_WINDOWS = [
    ("2020-03", "2020-06"),
    ("2022-02", "2022-06"),
    ("2025-07", "2025-08"),
]


class BVARSVForecaster(BasePanelForecaster):
    """
    Bayesian VAR(p) cu:
    - Selectie automata a hiperparametrului Minnesota lambda (Giannone-Lenza-Primiceri, 2015)
    - Ponderare robusta a socurilor extreme COVID/2022/2025 (Lenza-Primiceri, 2022)
    - Volatilitate adaptiva (EWMA SV) pe matricea de covarianta a reziduurilor
    - Prognoza conditionata de normă minimă (Waggoner-Zha, 1999) cand future_exog e furnizat
    """

    def __init__(
        self,
        lags: int = 3,
        macro_cols: Optional[Sequence[str]] = None,
        lambda_grid: Sequence[float] = (0.15, 0.25, 0.4, 0.65),
        n_draws: int = 200,
        seed: int = 42,
    ):
        self.lags = lags
        self.macro_cols = list(
            macro_cols
            or [
                "EURRON",
                "RO_NET_WAGE",
                "RO_IPI_INDEX",
                "ROBOR_3M",
                "BRENT",
                "TTF",
                "EA_HICP_TOT_X_NRG_FOOD",
            ]
        )
        self.lambda_grid = tuple(lambda_grid)
        self.n_draws = n_draws
        self.seed = seed
        self.name = "BVAR_SV_GLP"

    def _prepare_var_system(
        self,
        panel_train: pd.DataFrame,
        target_mom_sa: pd.Series,
    ) -> tuple[pd.DataFrame, List[str]]:
        idx = target_mom_sa.index
        df_p = panel_train.reindex(idx)
        sys_cols = {"TARGET": target_mom_sa}
        dlog_cols = []

        for col in self.macro_cols:
            if col not in df_p.columns:
                continue
            s = pd.to_numeric(df_p[col], errors="coerce")
            if s.notna().sum() < max(48, int(0.65 * len(idx))):
                continue
            if col in {"ROBOR_3M", "RO_POLICY", "RO_UNEMPLOYMENT_SA"}:
                sys_cols[col] = s.diff()
            else:
                sys_cols[col] = safe_dlog_pct(s)
                dlog_cols.append(col)

        var_df = pd.DataFrame(sys_cols, index=idx).dropna()
        return var_df, dlog_cols

    def _fit_minnesota_ridge(
        self,
        Y_mat: np.ndarray,
        weights: np.ndarray,
        lam: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Estimeaza BVAR(p) cu Minnesota prior analitic pentru o grila data de lambda."""
        t_total, n_vars = Y_mat.shape
        p = self.lags
        rows_x = []
        rows_y = []
        w_vec = []
        for t in range(p, t_total):
            lag_block = [Y_mat[t - lag] for lag in range(1, p + 1)]
            rows_x.append(np.concatenate(([1.0], *lag_block)))
            rows_y.append(Y_mat[t])
            w_vec.append(weights[t])

        X = np.asarray(rows_x, dtype=float)
        Y = np.asarray(rows_y, dtype=float)
        w = np.sqrt(np.asarray(w_vec, dtype=float))[:, None]

        # Standard deviation AR(1) pe fiecare serie pentru scalarea Minnesota
        sigmas = np.maximum(np.std(Y, axis=0, ddof=1), 0.05)

        k_dim = X.shape[1]
        B_post = np.zeros((k_dim, n_vars), dtype=float)

        Xw = X * w
        Yw = Y * w

        for i in range(n_vars):
            # Prior precision pe fiecare regresor: ((lag^2 * sigma_j) / (lam * theta * sigma_i))^2
            prec = np.zeros(k_dim, dtype=float)
            prec[0] = 1e-4  # intercept nepenalizat
            prior_mean = np.zeros(k_dim, dtype=float)
            idx_pos = 1
            for lag in range(1, p + 1):
                for j in range(n_vars):
                    theta = 1.0 if i == j else 0.5
                    sd_prior = (lam * theta * sigmas[i]) / ((lag**2) * sigmas[j])
                    prec[idx_pos] = 1.0 / max(sd_prior**2, 1e-6)
                    # Prior mean 0.15 pe primul lag propriu al inflatiei stationare, 0 pe restul
                    if lag == 1 and i == j:
                        prior_mean[idx_pos] = 0.15
                    idx_pos += 1

            P_mat = np.diag(prec)
            A_mat = Xw.T @ Xw + P_mat * (sigmas[i] ** 2)
            rhs = Xw.T @ Yw[:, i] + (P_mat @ prior_mean) * (sigmas[i] ** 2)
            B_post[:, i] = np.linalg.solve(A_mat, rhs)

        resid = Y - X @ B_post
        # Volatilitate adaptiva EWMA pentru Sigma_T (Lenza-Primiceri + SV)
        cov = np.cov(resid, rowvar=False) if len(resid) > n_vars + 2 else np.diag(sigmas**2)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        decay = 0.92
        cov_sv = cov.copy()
        for r_t in resid[-min(len(resid), 36) :]:
            cov_sv = decay * cov_sv + (1.0 - decay) * np.outer(r_t, r_t)
        cov_sv += 1e-5 * np.eye(n_vars)
        return B_post, resid, cov_sv, X

    @staticmethod
    def _companion_spectral_radius(B_post: np.ndarray, n_vars: int, lags: int) -> float:
        comp = np.zeros((n_vars * lags, n_vars * lags), dtype=float)
        comp[:n_vars, :] = B_post[1:, :].T
        if lags > 1:
            comp[n_vars:, :-n_vars] = np.eye(n_vars * (lags - 1))
        eigs = np.linalg.eigvals(comp)
        return float(np.max(np.abs(eigs)))

    def _select_glp_lambda(self, Y_mat: np.ndarray, weights: np.ndarray) -> float:
        """Selecteaza lambda minimizand eroarea de prognoza 1-step pe ultimele 12 luni de training."""
        if len(Y_mat) < self.lags + 24:
            return self.lambda_grid[0]
        val_n = min(12, len(Y_mat) // 5)
        Y_sub = Y_mat[:-val_n]
        w_sub = weights[:-val_n]
        best_lam = self.lambda_grid[0]
        best_score = np.inf
        for lam in self.lambda_grid:
            B, _, _, _ = self._fit_minnesota_ridge(Y_sub, w_sub, lam)
            if self._companion_spectral_radius(B, Y_mat.shape[1], self.lags) >= 0.98:
                continue
            errs = []
            for k in range(len(Y_mat) - val_n, len(Y_mat)):
                lag_block = [Y_mat[k - lag] for lag in range(1, self.lags + 1)]
                x_k = np.concatenate(([1.0], *lag_block))
                pred_k = x_k @ B
                errs.append((Y_mat[k, 0] - pred_k[0]) ** 2)
            mse = float(np.mean(errs))
            if mse < best_score:
                best_score = mse
                best_lam = lam
        return best_lam

    def _forecast_unconditional_paths(
        self,
        B: np.ndarray,
        cov_sv: np.ndarray,
        Y_init: np.ndarray,
        horizon: int,
        n_draws: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Genereaza `n_draws` traiectorii pe `horizon` pasi: shape (n_draws, horizon, n_vars)."""
        n_vars = Y_init.shape[1]
        p = self.lags
        chol = np.linalg.cholesky(cov_sv)
        paths = np.zeros((n_draws, horizon, n_vars), dtype=float)
        shocks = rng.standard_normal((n_draws, horizon, n_vars)) @ chol.T

        for d in range(n_draws):
            hist = list(Y_init[-p:])
            for h_i in range(horizon):
                lag_block = [hist[-lag] for lag in range(1, p + 1)]
                x_vec = np.concatenate(([1.0], *lag_block))
                y_next = x_vec @ B + shocks[d, h_i]
                paths[d, h_i] = y_next
                hist.append(y_next)
        return paths

    def _apply_waggoner_zha_conditioning(
        self,
        B: np.ndarray,
        cov_sv: np.ndarray,
        Y_init: np.ndarray,
        cond_targets: np.ndarray,
        cond_mask: np.ndarray,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Conditionare Waggoner-Zha (1999) pe traiectorii exogene impuse (`cond_mask`):
        calculeaza socurile de norma minima R' (R R')^-1 (r - y_uncond) in spatiul structural.
        """
        n_vars = Y_init.shape[1]
        p = self.lags
        chol = np.linalg.cholesky(cov_sv)

        # Calculam prognoza neconditionata
        y_uncond = np.zeros((horizon, n_vars), dtype=float)
        hist = list(Y_init[-p:])
        for h_i in range(horizon):
            lag_block = [hist[-lag] for lag in range(1, p + 1)]
            x_vec = np.concatenate(([1.0], *lag_block))
            y_next = x_vec @ B
            y_uncond[h_i] = y_next
            hist.append(y_next)

        # Matricele de raspuns la impuls MA(h): Psi_s (s = 0..horizon-1) * chol
        Psi = [np.eye(n_vars)]
        A_mats = [B[1 + lag * n_vars : 1 + (lag + 1) * n_vars, :].T for lag in range(p)]
        for s in range(1, horizon):
            psi_s = np.zeros((n_vars, n_vars), dtype=float)
            for lag in range(1, min(p, s) + 1):
                psi_s += A_mats[lag - 1] @ Psi[s - lag]
            Psi.append(psi_s)

        # Construim sistemul liniar R * eps_flat = r_gap
        cond_indices = np.argwhere(cond_mask)
        n_cond = len(cond_indices)
        n_eps = horizon * n_vars
        R = np.zeros((n_cond, n_eps), dtype=float)
        r_gap = np.zeros(n_cond, dtype=float)

        for row_i, (h_idx, v_idx) in enumerate(cond_indices):
            r_gap[row_i] = cond_targets[h_idx, v_idx] - y_uncond[h_idx, v_idx]
            for s in range(h_idx + 1):
                impact_block = (Psi[h_idx - s] @ chol)[v_idx, :]
                R[row_i, s * n_vars : (s + 1) * n_vars] = impact_block

        # Solutie de norma minima (Waggoner-Zha mean) + varianta conditionata
        RR_t = R @ R.T + 1e-8 * np.eye(n_cond)
        eps_star = R.T @ np.linalg.solve(RR_t, r_gap)
        eps_star = eps_star.reshape(horizon, n_vars)

        # Reconstruim traiectoria medie conditionata
        y_cond = np.zeros((horizon, n_vars), dtype=float)
        hist_c = list(Y_init[-p:])
        for h_i in range(horizon):
            lag_block = [hist_c[-lag] for lag in range(1, p + 1)]
            x_vec = np.concatenate(([1.0], *lag_block))
            y_next = x_vec @ B + chol @ eps_star[h_i]
            y_cond[h_i] = y_next
            hist_c.append(y_next)

        # Varianta conditionata pentru TARGET (index 0) prin proiectie ortogonala pe R
        target_vars = np.zeros(horizon, dtype=float)
        I_minus_P = np.eye(n_eps) - R.T @ np.linalg.solve(RR_t, R)
        for h_i in range(horizon):
            row_h = np.zeros(n_eps, dtype=float)
            for s in range(h_i + 1):
                row_h[s * n_vars : (s + 1) * n_vars] = (Psi[h_i - s] @ chol)[0, :]
            target_vars[h_i] = max(float(row_h @ I_minus_P @ row_h), 1e-6)

        return y_cond[:, 0], np.sqrt(target_vars)

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 48:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")

        var_df, _dlog_cols = self._prepare_var_system(panel_train, y_sa)
        if len(var_df) < 36 or var_df.shape[1] < 2:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        # Lenza-Primiceri (2022) shock scaling weights
        weights = np.ones(len(var_df), dtype=float)
        for s_str, e_str in SHOCK_WINDOWS:
            mask = (var_df.index >= pd.Period(s_str, "M")) & (var_df.index <= pd.Period(e_str, "M"))
            weights[mask] = 1.0 / 9.0

        Y_mat = var_df.to_numpy(dtype=float)
        lam = self._select_glp_lambda(Y_mat, weights)
        B, _resid, cov_sv, _X = self._fit_minnesota_ridge(Y_mat, weights, lam)

        # Verificam daca avem traiectorii conditionate in future_exog (ex. BRENT, TTF, EURRON)
        var_cols = list(var_df.columns)
        cond_targets = np.zeros((horizon, len(var_cols)), dtype=float)
        cond_mask = np.zeros((horizon, len(var_cols)), dtype=bool)

        if future_exog is not None:
            for v_i, col in enumerate(var_cols):
                if col == "TARGET" or col not in future_exog.columns or col not in panel_train.columns:
                    continue
                hist_tail = pd.to_numeric(panel_train[col], errors="coerce").dropna().iloc[-2:]
                if hist_tail.empty:
                    continue
                if col in {"ROBOR_3M", "RO_POLICY", "RO_UNEMPLOYMENT_SA"}:
                    fut_diff = pd.concat([hist_tail, future_exog[col]]).diff().reindex(fut_idx)
                else:
                    fut_diff = safe_dlog_pct(pd.concat([hist_tail, future_exog[col]])).reindex(fut_idx)
                valid_f = fut_diff.notna().to_numpy()
                if valid_f.any():
                    cond_targets[valid_f, v_i] = fut_diff.to_numpy(dtype=float)[valid_f]
                    cond_mask[valid_f, v_i] = True

        if cond_mask.any():
            mean_sa, std_sa = self._apply_waggoner_zha_conditioning(
                B, cov_sv, Y_mat, cond_targets, cond_mask, horizon
            )
        else:
            rng = np.random.default_rng(self.seed)
            paths = self._forecast_unconditional_paths(B, cov_sv, Y_mat, horizon, self.n_draws, rng)
            mean_sa = paths[:, :, 0].mean(axis=0)
            std_sa = np.maximum(paths[:, :, 0].std(axis=0, ddof=1), 0.05)

        mean_sa = np.clip(mean_sa, -10.0, 15.0)
        point = pd.Series(mean_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(std_sa, index=fut_idx))
