"""Engine de backtesting pseudo-real-time (expanding window, ragged-edge, reconstructie MoM -> YoY, bottom-up)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from inflation_ro.config_schemas import AllConfigs
from inflation_ro.evaluation.metrics import (
    directional_accuracy,
    gaussian_crps,
    gaussian_lps,
    mae,
    mean_bias,
    rmse,
)
from inflation_ro.features.pipeline import orthodox_easter_month_indicator
from inflation_ro.models.base import BaseBenchmarkForecaster, BasePanelForecaster, ForecastResult
from inflation_ro.preprocessing.ragged_edge import RaggedEdgeAligner
from inflation_ro.preprocessing.target_transforms import (
    index_to_mom_log,
    index_to_yoy,
    price_update_weights,
    reconstruct_forecast_paths,
)
from inflation_ro.preprocessing.tax_adjust import (
    build_headline_tax_wedge_series,
    build_tax_wedge_series,
    remove_first_round_tax_effects,
)

ForecasterType = Union[BaseBenchmarkForecaster, BasePanelForecaster]

DEFAULT_REGIMES: List[Tuple[str, str, str]] = [
    ("2018-2019 (Stabilitate)", "2018-01", "2019-12"),
    ("2020-2023 (COVID & Energie)", "2020-01", "2023-12"),
    ("2024-2026 (Consolidare & Liberalizare)", "2024-01", "2026-12"),
]

COMPONENT_INDEX_TO_CODE: Dict[str, str] = {
    "CORE_FOOD_PROC_INDEX": "CORE_FOOD_PROC",
    "CORE_NEIG_INDEX": "CORE_NEIG",
    "CORE_SERV_INDEX": "CORE_SERV",
    "EXOG_LFO_INDEX": "EXOG_LFO",
    "EXOG_FUELS_INDEX": "EXOG_FUELS",
    "EXOG_ENERGY_INDEX": "EXOG_ENERGY",
    "EXOG_ADMIN_INDEX": "EXOG_ADMIN",
    "EXOG_TOB_ALC_INDEX": "EXOG_TOB_ALC",
}

CORE_SUB_CODES = ("CORE_FOOD_PROC", "CORE_NEIG", "CORE_SERV")


@dataclass
class BacktestOutput:
    predictions: pd.DataFrame
    summary: pd.DataFrame
    by_regime: pd.DataFrame


def _get_tax_wedge_for_target(
    full_index: pd.PeriodIndex,
    target_index_col: str,
    configs: AllConfigs,
) -> pd.Series:
    if target_index_col in COMPONENT_INDEX_TO_CODE:
        return build_tax_wedge_series(
            full_index, configs.fiscal_calendar, COMPONENT_INDEX_TO_CODE[target_index_col]
        )
    if target_index_col in {"IPC_TOTAL_INDEX", "RO_CPI_INDEX", "RO_HICP_INDEX", "IAPC_CP00_INDEX"}:
        return build_headline_tax_wedge_series(
            full_index, configs.fiscal_calendar, configs.hierarchy.annual_ipc_weights
        )
    if target_index_col in {"CORE2_AJUSTAT_INDEX", "IAPC_CORE_INDEX"}:
        w_map = configs.hierarchy.annual_ipc_weights
        s = pd.Series(0.0, index=full_index)
        for code in CORE_SUB_CODES:
            c_wedge = build_tax_wedge_series(full_index, configs.fiscal_calendar, code)
            for p in full_index:
                if c_wedge.loc[p] != 0.0:
                    yr = str(p.year) if str(p.year) in w_map else sorted(w_map.keys())[-1]
                    core_sum = sum(w_map[yr][c] for c in CORE_SUB_CODES)
                    s.loc[p] += (w_map[yr][code] / core_sum) * c_wedge.loc[p]
        return s
    return pd.Series(0.0, index=full_index)


def _aggregate_metrics(df: pd.DataFrame, group_cols: List[str], bench_name: str = "AO_12M") -> pd.DataFrame:
    rows = []
    bench_df = df[df["model"] == bench_name][["target", "origin", "horizon", "yoy_pred"]].rename(
        columns={"yoy_pred": "bench_pred"}
    )
    merged = df.merge(bench_df, on=["target", "origin", "horizon"], how="left")

    for keys, grp in merged.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        yt = grp["yoy_true"].to_numpy(dtype=float)
        yp = grp["yoy_pred"].to_numpy(dtype=float)
        yo = grp["yoy_origin"].to_numpy(dtype=float)
        yb = grp["bench_pred"].to_numpy(dtype=float)
        sp = grp["yoy_std"].to_numpy(dtype=float)

        rec["n_obs"] = int(len(grp))
        rec["rmse_pp"] = rmse(yt, yp)
        rec["mae_pp"] = mae(yt, yp)
        rec["bias_pp"] = mean_bias(yt, yp)
        rec["dir_acc"] = directional_accuracy(yt, yp, yo)

        valid_b = np.isfinite(yb)
        if valid_b.any():
            denom = rmse(yt[valid_b], yb[valid_b])
            rec["theil_u_vs_ao"] = float(rmse(yt[valid_b], yp[valid_b]) / denom) if denom > 1e-9 else np.nan
        else:
            rec["theil_u_vs_ao"] = np.nan

        valid_s = np.isfinite(sp) & (sp > 0)
        rec["crps"] = gaussian_crps(yt[valid_s], yp[valid_s], sp[valid_s]) if valid_s.any() else np.nan
        rec["lps"] = gaussian_lps(yt[valid_s], yp[valid_s], sp[valid_s]) if valid_s.any() else np.nan
        rows.append(rec)

    return pd.DataFrame(rows)


def aggregate_bottom_up_components(
    comp_forecasts: Dict[str, ForecastResult],
    comp_hist_indices: Dict[str, pd.Series],
    weights_history: Optional[pd.DataFrame],
    fallback_weights: Dict[str, Dict[str, float]],
    subset_codes: Optional[Sequence[str]] = None,
    name: str = "BOTTOM_UP",
) -> ForecastResult:
    """
    Agrega prognozele MoM totale (incluzand taxe) ale subcomponentelor in MoM agregat
    folosind ponderile reale din anul respectiv sau ponderile actualizate prin price-updating.
    """
    codes = list(subset_codes or list(comp_forecasts.keys()))
    sample_idx = comp_forecasts[codes[0]].point.index

    # Construim dictionarul de ponderi pe anii acoperiti de orizont
    years_needed = sorted(set(sample_idx.year))
    year_weights: Dict[int, Dict[str, float]] = {}

    for yr in years_needed:
        if weights_history is not None and not weights_history.empty:
            yr_rows = weights_history[weights_history.index.year == yr]
            if not yr_rows.empty:
                row = yr_rows.iloc[0]
                year_weights[yr] = {c: float(row[c]) for c in COMPONENT_INDEX_TO_CODE.values() if c in row.index}
                continue
        if str(yr) in fallback_weights:
            year_weights[yr] = dict(fallback_weights[str(yr)])
            continue

        # Price-updating din cel mai recent an disponibil
        prev_yr = max(year_weights.keys()) if year_weights else max(int(k) for k in fallback_weights)
        base_w = year_weights[prev_yr] if prev_yr in year_weights else fallback_weights[str(prev_yr)]
        dec_prev_p = pd.Period(f"{prev_yr - 1}-12", freq="M")
        dec_curr_p = pd.Period(f"{prev_yr}-12", freq="M")
        if all(
            c in comp_hist_indices
            and dec_prev_p in comp_hist_indices[c].index
            and dec_curr_p in comp_hist_indices[c].index
            for c in base_w
        ):
            year_weights[yr] = price_update_weights(
                base_w,
                {c: float(comp_hist_indices[c].loc[dec_prev_p]) for c in base_w},
                {c: float(comp_hist_indices[c].loc[dec_curr_p]) for c in base_w},
            )
        else:
            year_weights[yr] = dict(base_w)

    agg_vals = np.zeros(len(sample_idx), dtype=float)
    agg_vars = np.zeros(len(sample_idx), dtype=float)
    for i, p in enumerate(sample_idx):
        w_map = year_weights[p.year]
        sub_sum = sum(w_map[c] for c in codes if c in w_map)
        for c in codes:
            w_norm = w_map[c] / max(sub_sum, 1e-9)
            fc = comp_forecasts[c]
            agg_vals[i] += w_norm * float(fc.point.iloc[i])
            if fc.std is not None:
                agg_vars[i] += (w_norm * float(fc.std.iloc[i])) ** 2

    return ForecastResult(
        model_name=name,
        point=pd.Series(agg_vals, index=sample_idx, name=name),
        std=pd.Series(np.sqrt(np.maximum(agg_vars, 1e-6)), index=sample_idx),
    )


class PseudoRealTimeBacktester:
    """Ruleaza backtesting pseudo-real-time (univariate + multivariate panel + bottom-up)."""

    def __init__(
        self,
        panel: pd.DataFrame,
        configs: AllConfigs,
        horizons: Sequence[int] = (1, 3, 6, 12, 18, 24),
        eval_start: str = "2018-01",
        eval_end: str = "2026-09",
        release_day_offset: int = 14,
        weights_history: Optional[pd.DataFrame] = None,
    ):
        self.panel = panel.sort_index()
        self.configs = configs
        self.aligner = RaggedEdgeAligner(configs.publication_lags)
        self.horizons = tuple(sorted(horizons))
        self.max_h = max(self.horizons)
        self.eval_start = pd.Period(eval_start, freq="M")
        self.eval_end = pd.Period(eval_end, freq="M")
        self.release_day_offset = release_day_offset
        self.weights_history = weights_history

    def _fit_predict_one(
        self,
        model: ForecasterType,
        masked_panel: pd.DataFrame,
        mom_clean: pd.Series,
        target_col: str,
        exog_tr: pd.DataFrame,
        exog_fu: pd.DataFrame,
    ) -> ForecastResult:
        if isinstance(model, BasePanelForecaster):
            return model.fit_predict_panel(
                panel_train=masked_panel,
                target_mom_train=mom_clean,
                target_col=target_col,
                horizon=self.max_h,
                future_exog=None,
            )
        return model.fit_predict(
            mom_clean,
            horizon=self.max_h,
            exog_train=exog_tr,
            exog_future=exog_fu,
        )

    def run(
        self,
        target_cols: Sequence[str],
        models: Sequence[ForecasterType] | Mapping[str, Sequence[ForecasterType]],
        min_train_obs: int = 48,
        bottom_up_specs: Optional[Dict[str, Tuple[str, Sequence[str], str]]] = None,
    ) -> BacktestOutput:
        """
        Ruleaza evaluarea OOS.
        `models`: fie o lista comuna de modele, fie un dict `{target_col: [modele]}`.
        `bottom_up_specs`: dict `{label: (target_col_agregat, [coduri_componente], model_componente)}`.
        """
        records = []
        max_p = self.panel.index.max()
        ext_index = pd.period_range(self.panel.index.min(), max_p + self.max_h + 1, freq="M")
        easter_all = orthodox_easter_month_indicator(ext_index).to_frame()

        all_targets = list(dict.fromkeys(list(target_cols)))
        true_yoy_map: Dict[str, pd.Series] = {}
        tax_wedge_map: Dict[str, pd.Series] = {}
        for t_col in all_targets:
            if t_col in self.panel.columns:
                true_yoy_map[t_col] = index_to_yoy(self.panel[t_col])
                tax_wedge_map[t_col] = _get_tax_wedge_for_target(ext_index, t_col, self.configs)

        origins = [p for p in self.panel.index if self.eval_start <= p <= self.eval_end]

        for origin in origins:
            as_of_date = origin.to_timestamp(how="end").normalize() + pd.Timedelta(days=self.release_day_offset)
            masked_panel = self.aligner.mask_future_releases(self.panel.loc[:origin], as_of_date)

            # Pastram prognozele pe componente pentru eventuala agregare bottom-up la acest origin
            comp_fc_total_mom: Dict[str, Dict[str, ForecastResult]] = {}
            comp_hist_map: Dict[str, pd.Series] = {}

            for t_col in all_targets:
                if t_col not in masked_panel.columns:
                    continue
                hist_idx = masked_panel[t_col].dropna().astype(float)
                if len(hist_idx) < min_train_obs:
                    continue

                last_obs_period = hist_idx.index[-1]
                mom_raw = index_to_mom_log(hist_idx).dropna()
                wedge_series = tax_wedge_map[t_col]
                mom_clean = remove_first_round_tax_effects(mom_raw, wedge_series)

                exog_tr = easter_all.loc[mom_clean.index]
                fut_periods = pd.period_range(last_obs_period + 1, periods=self.max_h, freq="M")
                exog_fu = easter_all.loc[fut_periods]
                fut_wedge = wedge_series.reindex(fut_periods).fillna(0.0)

                yoy_true_series = true_yoy_map[t_col]
                yoy_at_origin = float(yoy_true_series.get(last_obs_period, np.nan))

                t_models = models[t_col] if isinstance(models, Mapping) else models
                for model in t_models:
                    fc = self._fit_predict_one(model, masked_panel, mom_clean, t_col, exog_tr, exog_fu)
                    rec = reconstruct_forecast_paths(hist_idx, fc.point, fut_wedge)
                    q_yoy_map: Dict[float, pd.Series] = {}
                    if fc.quantiles is not None:
                        for q_tau in fc.quantiles.columns:
                            q_rec = reconstruct_forecast_paths(hist_idx, fc.quantiles[q_tau], fut_wedge)
                            q_yoy_map[float(q_tau)] = q_rec["yoy"]

                    if t_col in COMPONENT_INDEX_TO_CODE:
                        code = COMPONENT_INDEX_TO_CODE[t_col]
                        comp_hist_map[code] = hist_idx
                        comp_fc_total_mom.setdefault(model.name, {})[code] = ForecastResult(
                            model_name=model.name,
                            point=rec["mom_total"],
                            std=fc.std,
                        )

                    for h in self.horizons:
                        target_p = last_obs_period + h
                        if target_p not in yoy_true_series.index:
                            continue
                        y_true = float(yoy_true_series.loc[target_p])
                        if np.isnan(y_true):
                            continue
                        y_pred = float(rec.loc[target_p, "yoy"])
                        if fc.std is not None:
                            s_vals = fc.std.loc[:target_p].to_numpy(dtype=float)
                            k_win = min(len(s_vals), 12)
                            yoy_std = float(np.sqrt(np.sum(s_vals[-k_win:] ** 2)))
                        else:
                            yoy_std = float("nan")

                        row_rec: Dict[str, object] = {
                            "target": t_col,
                            "model": model.name,
                            "origin": str(last_obs_period),
                            "target_period": str(target_p),
                            "horizon": int(h),
                            "yoy_true": y_true,
                            "yoy_pred": y_pred,
                            "yoy_origin": yoy_at_origin,
                            "yoy_std": yoy_std,
                        }
                        for q_tau, q_yoy_s in q_yoy_map.items():
                            row_rec[f"yoy_q{int(round(q_tau * 100)):02d}"] = float(q_yoy_s.loc[target_p])
                        records.append(row_rec)

            # Agregare Bottom-Up daca toate componentele necesare au fost prognozate la acest origin
            if bottom_up_specs:
                w_hist_masked = (
                    self.weights_history.loc[:origin]
                    if self.weights_history is not None
                    else None
                )
                for bu_name, (agg_target_col, req_codes, comp_model_map) in bottom_up_specs.items():
                    if agg_target_col not in masked_panel.columns:
                        continue
                    hist_agg = masked_panel[agg_target_col].dropna().astype(float)
                    if len(hist_agg) < min_train_obs:
                        continue
                    # Selectam prognoza fiecarui cod din modelul desemnat
                    selected_fc: Dict[str, ForecastResult] = {}
                    for code in req_codes:
                        m_name = comp_model_map[code] if isinstance(comp_model_map, Mapping) else comp_model_map
                        if m_name in comp_fc_total_mom and code in comp_fc_total_mom[m_name]:
                            selected_fc[code] = comp_fc_total_mom[m_name][code]
                    if len(selected_fc) != len(req_codes):
                        continue

                    bu_fc = aggregate_bottom_up_components(
                        comp_forecasts=selected_fc,
                        comp_hist_indices=comp_hist_map,
                        weights_history=w_hist_masked,
                        fallback_weights=self.configs.hierarchy.annual_ipc_weights,
                        subset_codes=req_codes,
                        name=bu_name,
                    )
                    last_obs_agg = hist_agg.index[-1]
                    rec_bu = reconstruct_forecast_paths(hist_agg, bu_fc.point, future_tax_wedge=None)
                    yoy_true_agg = true_yoy_map[agg_target_col]
                    yoy_orig_agg = float(yoy_true_agg.get(last_obs_agg, np.nan))
                    for h in self.horizons:
                        target_p = last_obs_agg + h
                        if target_p not in yoy_true_agg.index:
                            continue
                        y_true = float(yoy_true_agg.loc[target_p])
                        if np.isnan(y_true):
                            continue
                        y_pred = float(rec_bu.loc[target_p, "yoy"])
                        s_vals = (
                            bu_fc.std.loc[:target_p].to_numpy(dtype=float)
                            if bu_fc.std is not None
                            else np.array([])
                        )
                        k_win = min(len(s_vals), 12)
                        yoy_std = float(np.sqrt(np.sum(s_vals[-k_win:] ** 2))) if k_win > 0 else float("nan")
                        records.append(
                            {
                                "target": agg_target_col,
                                "model": bu_name,
                                "origin": str(last_obs_agg),
                                "target_period": str(target_p),
                                "horizon": int(h),
                                "yoy_true": y_true,
                                "yoy_pred": y_pred,
                                "yoy_origin": yoy_orig_agg,
                                "yoy_std": yoy_std,
                            }
                        )

        pred_df = pd.DataFrame(records)
        if pred_df.empty:
            return BacktestOutput(predictions=pred_df, summary=pd.DataFrame(), by_regime=pd.DataFrame())

        tp = pd.PeriodIndex(pred_df["target_period"], freq="M")
        regime_labels = pd.Series("Alte", index=pred_df.index)
        for label, start_s, end_s in DEFAULT_REGIMES:
            mask = (tp >= pd.Period(start_s, "M")) & (tp <= pd.Period(end_s, "M"))
            regime_labels.loc[mask] = label
        pred_df["regime"] = regime_labels

        summary = _aggregate_metrics(pred_df, ["target", "model", "horizon"])
        by_regime = _aggregate_metrics(pred_df, ["target", "regime", "model", "horizon"])
        return BacktestOutput(predictions=pred_df, summary=summary, by_regime=by_regime)
