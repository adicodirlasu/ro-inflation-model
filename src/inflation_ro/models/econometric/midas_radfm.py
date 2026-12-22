"""Modele U-MIDAS (date zilnice/T+0) si RA-DFM (Kalman Filter EM pe panel ragged-edge)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    ridge_fit,
    safe_dlog_pct,
    seasonal_series_for_index,
)


class UMIDASForecaster(BasePanelForecaster):
    """
    U-MIDAS / Ridge-MIDAS direct multi-step (h=1..6 cu indicatori T+0/high-frequency,
    tranzitie lina catre media istorica/AR pe orizonturile 7..24).
    """

    def __init__(self, ridge_alpha: float = 8.0, hf_horizon: int = 6):
        self.ridge_alpha = ridge_alpha
        self.hf_horizon = hf_horizon
        self.name = "UMIDAS"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 42:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")

        # Extragem toate seriile high-frequency/T+0 disponibile in panel_train (inclusiv ultima luna partiala)
        df_p = panel_train.reindex(pd.period_range(idx.min(), panel_train.index.max(), freq="M"))
        hf_feats = {
            "ar1": y_sa,
            "ar2": y_sa.shift(1),
            "ar3": y_sa.shift(2),
        }
        for col in ("EURRON_D_EOP", "EURRON", "BRENT", "TTF"):
            if col in df_p.columns:
                hf_feats[f"d_{col}"] = safe_dlog_pct(df_p[col])
        for col in (
            "EURRON_D_RVOL",
            "ROBOR_3M_EOP",
            "RO_YIELD_SLOPE_10Y_1Y",
            "EI_BSCO_M__BS-PT-NY__BAL",
            "CFA_INFLATION_12M",
        ):
            if col in df_p.columns:
                hf_feats[col] = pd.to_numeric(df_p[col], errors="coerce")

        X_all = pd.DataFrame(hf_feats, index=df_p.index).ffill(limit=2)
        # Punctul curent de informatie disponibil (poate fi t=idx[-1] sau chiar t+1 pentru curs/Brent T+0!)
        x_origin = X_all.loc[idx[-1]].fillna(0.0).to_numpy(dtype=float)

        preds_sa = np.zeros(horizon, dtype=float)
        stds = np.zeros(horizon, dtype=float)
        long_run_mean = float(y_sa.iloc[-24:].mean())
        base_sd = max(float(y_sa.std(ddof=1)), 0.1)

        max_direct = min(self.hf_horizon, horizon)
        for h in range(1, max_direct + 1):
            y_target = y_sa.shift(-h).reindex(idx)
            X_tr_df = X_all.reindex(idx)
            valid = y_target.notna() & X_tr_df.notna().all(axis=1)
            if valid.sum() < 24:
                preds_sa[h - 1] = long_run_mean
                stds[h - 1] = base_sd
                continue

            X_tr = X_tr_df.loc[valid].to_numpy(dtype=float)
            y_tr = y_target.loc[valid].to_numpy(dtype=float)
            mu_x = X_tr.mean(axis=0)
            sd_x = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
            Xz = (X_tr - mu_x) / sd_x
            x0z = (x_origin - mu_x) / sd_x

            b0, beta = ridge_fit(Xz, y_tr, alpha=self.ridge_alpha)
            resid = y_tr - (b0 + Xz @ beta)
            preds_sa[h - 1] = float(np.clip(b0 + np.dot(beta, x0z), -10.0, 15.0))
            stds[h - 1] = max(float(np.std(resid, ddof=1)), 0.08)

        # Pentru h > max_direct: amortizare lina din ultima prognoza directa catre media de fond
        if horizon > max_direct:
            last_p = preds_sa[max_direct - 1]
            last_s = stds[max_direct - 1]
            for h in range(max_direct + 1, horizon + 1):
                decay = 0.85 ** (h - max_direct)
                preds_sa[h - 1] = long_run_mean + decay * (last_p - long_run_mean)
                stds[h - 1] = float(np.sqrt(last_s**2 + 0.04 * (h - max_direct)))

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))


class RADFMForecaster(BasePanelForecaster):
    """
    Release-Augmented Dynamic Factor Model (Doz, Giannone & Reichlin, 2011):
    extrage factori latenti prin EM + Kalman Filter gestionand nativ NaN-urile ragged-edge,
    proiecteaza factorii cu VAR(1) si mapeaza pe target_mom_sa.
    """

    def __init__(self, n_factors: int = 3, max_em_iter: int = 12, panel_cols: Optional[Sequence[str]] = None):
        self.n_factors = n_factors
        self.max_em_iter = max_em_iter
        self.panel_cols = list(
            panel_cols
            or [
                "EURRON",
                "RO_NET_WAGE",
                "RO_PPI",
                "RO_IPI_INDEX",
                "RO_RETAIL_INDEX",
                "RO_UNEMPLOYMENT_SA",
                "ROBOR_3M",
                "BRENT",
                "TTF",
                "EA_HICP_TOT_X_NRG_FOOD",
                "IPC_TRIMMED_MEAN_15_MOM",
                "IPC_DIFFUSION_GT3",
                "CFA_INFLATION_12M",
                "EI_BSCO_M__BS-PT-NY__BAL",
                "EI_BSIN_M_R2__BS-ICI__BAL",
                "EI_BSRT_M_R2__BS-RCI__BAL",
            ]
        )
        self.name = "RA_DFM"

    def _build_standardized_panel(
        self, panel_train: pd.DataFrame, y_sa: pd.Series
    ) -> tuple[np.ndarray, float, float]:
        full_idx = pd.period_range(y_sa.index.min(), panel_train.index.max(), freq="M")
        df_p = panel_train.reindex(full_idx)
        cols = {"TARGET": y_sa.reindex(full_idx)}

        stat_log = {
            "EURRON",
            "RO_NET_WAGE",
            "RO_IPI_INDEX",
            "RO_RETAIL_INDEX",
            "BRENT",
            "TTF",
            "EA_HICP_TOT_X_NRG_FOOD",
        }
        for c in self.panel_cols:
            if c not in df_p.columns:
                continue
            s = pd.to_numeric(df_p[c], errors="coerce")
            if s.notna().sum() < 24:
                continue
            cols[c] = safe_dlog_pct(s) if c in stat_log else s.diff()

        mat_df = pd.DataFrame(cols, index=full_idx)
        mu = mat_df.mean(axis=0).fillna(0.0)
        sd = mat_df.std(axis=0, ddof=1).replace(0.0, 1.0).fillna(1.0)
        Z = ((mat_df - mu) / sd).to_numpy(dtype=float)
        return Z, float(mu["TARGET"]), float(sd["TARGET"])

    def _em_kalman_factors(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Estimeaza factorii F_t (T x r), incarcarile Lambda (N x r) si matricea de tranzitie A (r x r)."""
        T, N = Z.shape
        r = min(self.n_factors, max(N - 1, 1))
        obs_mask = np.isfinite(Z)

        # Initializare prin imputare cu 0 pe date standardizate si SVD
        Z_imp = np.where(obs_mask, Z, 0.0)
        u, s, vt = np.linalg.svd(Z_imp, full_matrices=False)
        F = u[:, :r] * s[:r]
        Lambda = vt[:r, :].T

        A = 0.5 * np.eye(r)
        Q = 0.3 * np.eye(r)
        R_diag = np.full(N, 0.5, dtype=float)

        for _ in range(self.max_em_iter):
            # M-step: actualizare Lambda, R si VAR(1) A, Q
            FtF = F.T @ F + 1e-4 * np.eye(r)
            Lambda = np.linalg.solve(FtF, F.T @ Z_imp).T
            E = Z_imp - F @ Lambda.T
            R_diag = np.maximum(np.mean(E**2, axis=0), 0.05)

            F_lag = F[:-1]
            F_cur = F[1:]
            A = np.linalg.solve(F_lag.T @ F_lag + 1e-3 * np.eye(r), F_lag.T @ F_cur).T
            # Asiguram stabilitatea A
            eig_max = float(np.max(np.abs(np.linalg.eigvals(A))))
            if eig_max >= 0.96:
                A = A * (0.95 / eig_max)
            resid_f = F_cur - F_lag @ A.T
            Q = (resid_f.T @ resid_f) / max(len(resid_f), 1) + 1e-4 * np.eye(r)

            # E-step: Filtru Kalman tratand exact NaN-urile din randul t (ragged edge!)
            F_filt = np.zeros((T, r), dtype=float)
            P_filt = np.zeros((T, r, r), dtype=float)
            f_prev = np.zeros(r, dtype=float)
            P_prev = np.eye(r)

            for t in range(T):
                f_pred = A @ f_prev
                P_pred = A @ P_prev @ A.T + Q
                idx_obs = np.where(obs_mask[t])[0]
                if len(idx_obs) > 0:
                    C = Lambda[idx_obs, :]
                    y_obs = Z[t, idx_obs]
                    R_sub = np.diag(R_diag[idx_obs])
                    S_inn = C @ P_pred @ C.T + R_sub
                    K = P_pred @ C.T @ np.linalg.inv(S_inn)
                    f_upd = f_pred + K @ (y_obs - C @ f_pred)
                    P_upd = (np.eye(r) - K @ C) @ P_pred
                else:
                    f_upd, P_upd = f_pred, P_pred
                F_filt[t] = f_upd
                P_filt[t] = P_upd
                f_prev, P_prev = f_upd, P_upd

            F = F_filt
            Z_pred = F @ Lambda.T
            Z_imp = np.where(obs_mask, Z, Z_pred)

        return F, Lambda, A, Q

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 42:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")

        Z, mu_t, sd_t = self._build_standardized_panel(panel_train, y_sa)
        if Z.shape[1] < 2:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        F, Lambda, A, Q = self._em_kalman_factors(Z)
        # Regresie Ridge de la factori (+ AR1 rezidual) catre target_sa
        f_last = F[-1]
        lam_target = Lambda[0, :]  # randul 0 este TARGET
        # Ajustare finala direct pe observatiile TARGET non-NaN pentru calibrare exacta
        valid_t = np.isfinite(Z[:, 0])
        if valid_t.sum() >= 24:
            b0, beta_f = ridge_fit(F[valid_t], Z[valid_t, 0], alpha=2.0)
        else:
            b0, beta_f = 0.0, lam_target

        resid_z = Z[valid_t, 0] - (b0 + F[valid_t] @ beta_f)
        sigma_obs = max(float(np.std(resid_z, ddof=1)) * sd_t, 0.08)

        # Proiectie factori pe h = 1..horizon
        # Daca ultima luna din panel_train este dupa y.index[-1], sarim pasul corespunzator
        extra_months = max(0, (panel_train.index.max() - idx[-1]).n)
        f_cur = f_last.copy()
        for _ in range(extra_months):
            pass  # F[-1] este deja la panel_train.index.max()

        preds_sa = []
        stds = []
        P_cur = np.zeros_like(Q)
        f_proj = f_cur.copy()
        # Proiectam de la idx[-1] folosind state-space-ul filtrat peste ragged-edge
        steps_needed = horizon
        for h_i in range(steps_needed):
            f_proj = A @ f_proj
            P_cur = A @ P_cur @ A.T + Q
            z_pred = float(b0 + np.dot(beta_f, f_proj))
            y_pred = float(np.clip(mu_t + sd_t * z_pred, -10.0, 15.0))
            preds_sa.append(y_pred)
            var_f = float(beta_f @ P_cur @ beta_f) * (sd_t**2)
            stds.append(float(np.sqrt(max(sigma_obs**2 + var_f, 1e-4))))

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
