"""Adaptive Conformal Inference (Gibbs & Candes, 2021) + EnbPI raw-residual pentru Fan Charts."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_NOMINAL_LEVELS: Tuple[float, ...] = (0.50, 0.80, 0.90)
_Z_PRIOR: Dict[int, float] = {50: 0.674, 80: 1.282, 90: 1.645}


def _conformal_raw_bounds(
    signed_errs: Sequence[float],
    alpha_t: float,
    horizon: int,
    nominal_level: float,
) -> tuple[float, float]:
    """
    Calculeaza marginile conformale (half_lo, half_hi) direct in puncte procentuale (pp) din
    erorile semnate `y - mu`, cu prag minim teoretic si asimetrie empirica marginita [0.80, 1.25].
    """
    arr = np.asarray(signed_errs, dtype=float)
    n_buf = max(len(arr), 1)
    q_level = float(np.clip((1.0 - alpha_t) * ((n_buf + 1.0) / n_buf), 0.05, 1.0))
    q_emp = float(np.quantile(np.abs(arr), q_level))

    nom_pct = int(round(float(nominal_level) * 100))
    z_nom = _Z_PRIOR.get(nom_pct, 1.282)
    floor_pp = z_nom * max(0.35 * np.sqrt(float(horizon)), 0.25)
    q_base = max(q_emp, floor_pp)

    pos = arr[arr > 0]
    neg = -arr[arr < 0]
    if len(pos) >= 4 and len(neg) >= 4:
        med_pos = float(np.median(pos))
        med_neg = float(np.median(neg))
        avg_m = max(0.5 * (med_pos + med_neg), 1e-4)
        skew_hi = float(np.clip(med_pos / avg_m, 0.80, 1.25))
        skew_lo = float(np.clip(med_neg / avg_m, 0.80, 1.25))
    else:
        skew_hi = 1.0
        skew_lo = 1.0

    return max(q_base * skew_lo, 0.15), max(q_base * skew_hi, 0.15)


def run_causal_aci_backtest(
    oos_df: pd.DataFrame,
    target_col: str,
    model_name: str,
    nominal_levels: Sequence[float] = DEFAULT_NOMINAL_LEVELS,
    gamma: float = 0.05,
    window: int = 48,
    min_warmup: int = 12,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ruleaza calibrarea cauzala EnbPI + Adaptive Conformal Inference (ACI) pe erorile brute (pp),
    cu scalare real-time pe volatilitatea realizata h=1 pentru reactie rapida la schimbari de regim.
    """
    sub = oos_df[(oos_df["target"] == target_col) & (oos_df["model"] == model_name)].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    sub["origin_p"] = pd.PeriodIndex(sub["origin"], freq="M")
    sub["target_p"] = pd.PeriodIndex(sub["target_period"], freq="M")

    # Seria real-time de erori absolute la h=1 (observabila fara intarziere de 12-24M la origin)
    g1 = sub[sub["horizon"] == 1].sort_values("origin_p").copy()
    if not g1.empty:
        g1["ae1"] = (g1["yoy_true"] - g1["yoy_pred"]).abs()
        g1_by_tp = g1.set_index("target_p")["ae1"].dropna()
    else:
        g1_by_tp = pd.Series(dtype=float)

    path_records: Dict[tuple[str, int], Dict[str, object]] = {}
    summary_rows: List[Dict[str, object]] = []

    for h_val, gh in sub.groupby("horizon"):
        gh = gh.sort_values("origin_p").copy()
        if len(gh) <= min_warmup:
            continue

        for level in nominal_levels:
            alpha_nom = 1.0 - float(level)
            alpha_t = alpha_nom
            resid_buf: List[float] = []
            issued_bounds: Dict[pd.Period, tuple[float, float]] = {}
            updated_origins = set()

            hits = []
            widths = []
            last_h_lo, last_h_hi = 1.0, 1.0

            for _, row in gh.iterrows():
                orig_p = row["origin_p"]
                mu_cur = float(row["yoy_pred"])
                yt_cur = float(row["yoy_true"])

                # Actualizam bufferul & alpha_t STRICT cu realizari: target_p <= orig_p
                past_mask = (gh["target_p"] <= orig_p) & (~gh["origin_p"].isin(updated_origins))
                newly_realized = gh[past_mask].sort_values("target_p")
                for _, p_row in newly_realized.iterrows():
                    p_orig = p_row["origin_p"]
                    updated_origins.add(p_orig)
                    yp_past = float(p_row["yoy_pred"])
                    yt_past = float(p_row["yoy_true"])
                    if not (np.isfinite(yp_past) and np.isfinite(yt_past)):
                        continue
                    e_signed = yt_past - yp_past
                    resid_buf.append(e_signed)
                    if len(resid_buf) > window:
                        resid_buf.pop(0)

                    if p_orig in issued_bounds:
                        lo_p, hi_p = issued_bounds[p_orig]
                        err_t = 1.0 if (yt_past < lo_p or yt_past > hi_p) else 0.0
                        alpha_t = float(np.clip(alpha_t + gamma * (alpha_nom - err_t), 0.01, 0.50))

                if len(resid_buf) >= min_warmup:
                    h_lo, h_hi = _conformal_raw_bounds(resid_buf, alpha_t, int(h_val), level)
                    if int(h_val) > 1 and not g1_by_tp.empty:
                        rt_past = g1_by_tp[g1_by_tp.index <= orig_p]
                        if len(rt_past) >= 12:
                            rt_ratio = float(
                                np.clip(rt_past.iloc[-6:].mean() / max(rt_past.mean(), 0.10), 0.80, 1.45)
                            )
                            h_lo *= rt_ratio
                            h_hi *= rt_ratio

                    lo_val = mu_cur - h_lo
                    hi_val = mu_cur + h_hi
                    issued_bounds[orig_p] = (lo_val, hi_val)
                    last_h_lo, last_h_hi = h_lo, h_hi

                    if np.isfinite(yt_cur):
                        hit = 1.0 if (lo_val <= yt_cur <= hi_val) else 0.0
                        hits.append(hit)
                        widths.append(hi_val - lo_val)

                        key = (str(orig_p), int(h_val))
                        rec = path_records.setdefault(
                            key,
                            {
                                "target": target_col,
                                "model": model_name,
                                "origin": str(orig_p),
                                "target_period": str(row["target_p"]),
                                "horizon": int(h_val),
                                "yoy_true": yt_cur,
                                "yoy_pred": mu_cur,
                                "yoy_std": float(row["yoy_std"]),
                            },
                        )
                        lvl_pct = int(round(float(level) * 100))
                        rec[f"lo{lvl_pct}"] = lo_val
                        rec[f"hi{lvl_pct}"] = hi_val
                        rec[f"hit{lvl_pct}"] = hit

            if hits:
                emp_cov = float(np.mean(hits) * 100.0)
                nom_pct = int(round(float(level) * 100))
                summary_rows.append(
                    {
                        "target": target_col,
                        "model": model_name,
                        "horizon": int(h_val),
                        "nominal_pct": nom_pct,
                        "n_eval": len(hits),
                        "empirical_cov_pct": emp_cov,
                        "cov_error_pp": emp_cov - float(nom_pct),
                        "avg_width_pp": float(np.mean(widths)),
                        "latest_half_lo": float(last_h_lo),
                        "latest_half_hi": float(last_h_hi),
                        "latest_alpha_t": float(alpha_t),
                    }
                )

    paths_df = pd.DataFrame(path_records.values())
    if not paths_df.empty:
        for low_c, high_c in [("lo90", "lo80"), ("lo80", "lo50"), ("lo50", "yoy_pred")]:
            if low_c in paths_df.columns and high_c in paths_df.columns:
                paths_df[low_c] = np.minimum(paths_df[low_c], paths_df[high_c])
        for low_c, high_c in [("yoy_pred", "hi50"), ("hi50", "hi80"), ("hi80", "hi90")]:
            if low_c in paths_df.columns and high_c in paths_df.columns:
                paths_df[high_c] = np.maximum(paths_df[high_c], paths_df[low_c])

    return paths_df, pd.DataFrame(summary_rows)


def apply_aci_bands_to_live_forecast(
    live_df: pd.DataFrame,
    aci_summary_df: pd.DataFrame,
    target_col: str,
    live_model_name: str,
    cal_model_name: str,
    base_std_by_h: Optional[Dict[int, float]] = None,
) -> pd.DataFrame:
    """
    Aplica semi-latimile calibrate prin ACI (`latest_half_lo`, `latest_half_hi`) cu anvelopa
    monoton nedescrescatoare pe orizonturile ancora si interpolare neteda pe 1..24M.
    """
    sub = live_df[(live_df["target"] == target_col) & (live_df["model"] == live_model_name)].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["period_p"] = pd.PeriodIndex(sub["period"], freq="M")
    sub = sub.sort_values("period_p").reset_index(drop=True)
    n_h = len(sub)
    hs_grid = np.arange(1, n_h + 1, dtype=float)

    cal = (
        aci_summary_df[
            (aci_summary_df["target"] == target_col) & (aci_summary_df["model"] == cal_model_name)
        ]
        if not aci_summary_df.empty
        else pd.DataFrame()
    )
    if base_std_by_h:
        std_hs = np.asarray(sorted(base_std_by_h.keys()), dtype=float)
        std_vals = np.asarray([base_std_by_h[int(k)] for k in std_hs], dtype=float)
        sd_curve = np.interp(hs_grid, std_hs, std_vals)
    else:
        sd_curve = np.array([0.45 * np.sqrt(min(h, 14)) for h in hs_grid], dtype=float)

    out = sub[["target", "model", "period", "index_level", "mom_total", "yoy", "a12"]].copy()
    yoy_pt = out["yoy"].to_numpy(dtype=float)

    for lvl in (50, 80, 90):
        c_lvl = cal[cal["nominal_pct"] == lvl].sort_values("horizon") if not cal.empty else pd.DataFrame()
        if not c_lvl.empty and {"latest_half_lo", "latest_half_hi"}.issubset(c_lvl.columns):
            cal_hs = c_lvl["horizon"].to_numpy(dtype=float)
            # Anvelopa monoton nedescrescatoare pe orizonturi, plafonata rezonabil pentru stabilitate
            raw_lo = np.maximum.accumulate(c_lvl["latest_half_lo"].to_numpy(dtype=float))
            raw_hi = np.maximum.accumulate(c_lvl["latest_half_hi"].to_numpy(dtype=float))
            half_lo = np.interp(hs_grid, cal_hs, raw_lo)
            half_hi = np.interp(hs_grid, cal_hs, raw_hi)
        else:
            z_val = _Z_PRIOR.get(lvl, 1.282)
            half_lo = z_val * sd_curve
            half_hi = z_val * sd_curve

        out[f"lo{lvl}"] = yoy_pt - half_lo
        out[f"hi{lvl}"] = yoy_pt + half_hi

    out["lo50"] = np.minimum(out["lo50"], out["yoy"])
    out["lo80"] = np.minimum(out["lo80"], out["lo50"])
    out["lo90"] = np.minimum(out["lo90"], out["lo80"])
    out["hi50"] = np.maximum(out["hi50"], out["yoy"])
    out["hi80"] = np.maximum(out["hi80"], out["hi50"])
    out["hi90"] = np.maximum(out["hi90"], out["hi80"])
    return out
