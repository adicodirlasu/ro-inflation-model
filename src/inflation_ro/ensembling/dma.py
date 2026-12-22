"""Dynamic Model Averaging — DMA (Raftery, Karny & Ettler, 2010) strict cauzal OOS."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm


class DynamicModelAveraging:
    """Actualizeaza recursiv ponderile bayesiene cu forgetting factor alpha si likelihood Gaussian."""

    def __init__(self, forgetting_factor: float = 0.95, min_weight: float = 0.01, z_clip: float = 4.5):
        self.alpha = float(forgetting_factor)
        self.min_weight = float(min_weight)
        self.z_clip = float(z_clip)

    def combine(
        self,
        preds_df: pd.DataFrame,
        target_col: str,
        candidate_models: Sequence[str],
        name: str = "ENS_DMA",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        sub = preds_df[(preds_df["target"] == target_col) & (preds_df["model"].isin(candidate_models))].copy()
        if sub.empty:
            return pd.DataFrame(), pd.DataFrame()

        out_rows: List[Dict[str, object]] = []
        w_rows: List[Dict[str, object]] = []

        for h_val, grp_h in sub.groupby("horizon"):
            piv_mu = grp_h.pivot(index="origin", columns="model", values="yoy_pred")
            piv_sd = grp_h.pivot(index="origin", columns="model", values="yoy_std")
            meta = (
                grp_h.drop_duplicates("origin")
                .set_index("origin")[["target_period", "yoy_true", "yoy_origin", "regime"]]
                .copy()
            )
            meta["origin_p"] = pd.PeriodIndex(meta.index, freq="M")
            meta["target_p"] = pd.PeriodIndex(meta["target_period"], freq="M")
            order_origins = meta.sort_values("origin_p").index.tolist()

            avail = [m for m in candidate_models if m in piv_mu.columns]
            n_m = len(avail)
            if n_m == 0:
                continue

            post_w = np.full(n_m, 1.0 / n_m, dtype=float)
            updated_origins = set()

            for origin in order_origins:
                origin_p = meta.loc[origin, "origin_p"]
                # Actualizam DMA strict cu realizarile devenite observabile: target_p <= origin_p
                newly_realized = meta[
                    (meta["target_p"] <= origin_p) & (~meta.index.isin(updated_origins))
                ].sort_values("target_p")

                for past_orig, p_meta in newly_realized.iterrows():
                    updated_origins.add(past_orig)
                    y_real = float(p_meta["yoy_true"])
                    if not np.isfinite(y_real):
                        continue
                    pred_prior = np.power(np.maximum(post_w, 1e-8), self.alpha)
                    pred_prior /= pred_prior.sum()

                    mus_p = piv_mu.loc[past_orig, avail].to_numpy(dtype=float)
                    sds_p = piv_sd.loc[past_orig, avail].to_numpy(dtype=float)
                    sds_p = np.where(np.isfinite(sds_p) & (sds_p > 0.15), sds_p, 1.0)
                    valid = np.isfinite(mus_p)
                    if not valid.any():
                        continue
                    z_vals = np.clip((y_real - mus_p[valid]) / sds_p[valid], -self.z_clip, self.z_clip)
                    lik = np.ones(n_m, dtype=float)
                    lik[valid] = np.maximum(norm.pdf(z_vals) / sds_p[valid], 1e-8)

                    raw_post = pred_prior * lik
                    if raw_post.sum() > 0:
                        post_w = raw_post / raw_post.sum()
                        floor = self.min_weight / n_m
                        post_w = (1.0 - self.min_weight) * post_w + floor
                        post_w /= post_w.sum()

                # Prognoza la origin cu ponderile predictie curente
                w_use = np.power(np.maximum(post_w, 1e-8), self.alpha)
                w_use /= w_use.sum()
                mu_row = piv_mu.loc[origin, avail].to_numpy(dtype=float)
                sd_row = piv_sd.loc[origin, avail].to_numpy(dtype=float)
                valid_cur = np.isfinite(mu_row)
                if not valid_cur.any():
                    continue
                wv = w_use[valid_cur]
                wv /= wv.sum()
                mus_c = mu_row[valid_cur]
                mu_comb = float(np.dot(wv, mus_c))

                sds_c = sd_row[valid_cur]
                if np.all(np.isfinite(sds_c) & (sds_c > 0)):
                    var_c = float(np.dot(wv, sds_c**2 + (mus_c - mu_comb) ** 2))
                    sd_comb = float(np.sqrt(max(var_c, 1e-6)))
                else:
                    sd_comb = float(np.std(mus_c, ddof=0) + 0.5)

                m_row = meta.loc[origin]
                out_rows.append(
                    {
                        "target": target_col,
                        "model": name,
                        "origin": str(origin),
                        "target_period": str(m_row["target_period"]),
                        "horizon": int(h_val),
                        "yoy_true": float(m_row["yoy_true"]),
                        "yoy_pred": mu_comb,
                        "yoy_origin": float(m_row["yoy_origin"]),
                        "yoy_std": sd_comb,
                        "regime": str(m_row["regime"]),
                    }
                )
                w_rec: Dict[str, object] = {"target": target_col, "horizon": int(h_val), "origin": str(origin)}
                for idx_m, m_name in enumerate(avail):
                    w_rec[f"w_{m_name}"] = float(w_use[idx_m])
                w_rows.append(w_rec)

        return pd.DataFrame(out_rows), pd.DataFrame(w_rows)


def combine_dma(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    forgetting_factor: float = 0.95,
    name: str = "ENS_DMA",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Wrapper functional pentru DMA strict cauzal pe panelul OOS."""
    return DynamicModelAveraging(forgetting_factor=forgetting_factor).combine(
        preds_df, target_col, candidate_models, name=name
    )
