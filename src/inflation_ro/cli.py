"""CLI principal pentru validare, ingestie, master panel, benchmark-uri si Fazele 3-6."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inflation_ro.config_schemas import load_and_validate_configs, load_yaml
from inflation_ro.ensembling import (
    combine_convex_stacking,
    combine_dma,
    combine_equal_trimmed,
    combine_horizon_blend,
    combine_inverse_rmse,
    combine_prediction_pool,
    fit_convex_stacking_weights,
    horizon_blend_weights,
)
from inflation_ro.evaluation.backtest import (
    COMPONENT_INDEX_TO_CODE,
    CORE_SUB_CODES,
    PseudoRealTimeBacktester,
    _aggregate_metrics,
    _get_tax_wedge_for_target,
    aggregate_bottom_up_components,
)
from inflation_ro.evaluation.metrics import pinball_loss
from inflation_ro.evaluation.statistical_tests import (
    diebold_mariano_hln,
    giacomini_white_test,
    mincer_zarnowitz_test,
    model_confidence_set,
    pesaran_timmermann_test,
    pit_calibration_diagnostics,
)
from inflation_ro.explainability import (
    compute_bvar_irf_and_hd,
    compute_component_contributions,
    compute_grouped_shap_drivers,
)
from inflation_ro.ingestion.bnr_ins_client import load_manual_core_series
from inflation_ro.ingestion.eurostat_client import (
    fetch_dg_ecfin_surveys,
    fetch_hicp_monthly,
    fetch_hicp_weights,
)
from inflation_ro.ingestion.forward_curves import load_forward_curves
from inflation_ro.ingestion.gdrive_sync import download_gdrive_file, list_gdrive_folder
from inflation_ro.ingestion.local_macro import (
    load_onedrive_daily,
    load_onedrive_monthly,
    load_onedrive_quarterly_gdp,
    save_dataframe,
)
from inflation_ro.ingestion.master_panel import _read_processed, build_master_panel
from inflation_ro.models.base import BaseBenchmarkForecaster, ForecastResult
from inflation_ro.models.benchmarks import (
    ARForecaster,
    AtkesonOhanianForecaster,
    SARIMAXForecaster,
    UCSVForecaster,
)
from inflation_ro.models.bridge import IPCHICPBridgeModel
from inflation_ro.models.econometric import (
    ARDLECMForecaster,
    BVARSVForecaster,
    HybridNKPCForecaster,
    RADFMForecaster,
    ServicesWageNKPCForecaster,
    UMIDASForecaster,
)
from inflation_ro.models.exogenous import (
    AdministeredModel,
    EnergyScenarioModel,
    FuelsModel,
    LFOModel,
    TobaccoAlcoholModel,
)
from inflation_ro.models.ml import (
    AdaptiveLassoForecaster,
    ConstrainedLightGBMForecaster,
    ElasticNetForecaster,
    MacroRandomForestForecaster,
    QuantileGBDTForecaster,
    QuantileRandomForestForecaster,
    RandomForestForecaster,
    ResidualBoostingForecaster,
)
from inflation_ro.preprocessing.ragged_edge import RaggedEdgeAligner
from inflation_ro.preprocessing.target_transforms import index_to_mom_log, index_to_yoy, reconstruct_forecast_paths
from inflation_ro.preprocessing.tax_adjust import remove_first_round_tax_effects
from inflation_ro.reconciliation import (
    BOTTOM_CODES,
    HIERARCHY_NODES,
    NODE_TO_INDEX_COL,
    build_summing_matrix,
    check_coherence_error,
    mint_reconcile,
    reconcile_hierarchy_dataframe,
    resolve_weights_for_year,
    schafer_strimmer_shrinkage_cov,
)
from inflation_ro.reporting import (
    export_executive_excel,
    select_key_forecast_dates,
    write_executive_markdown_report,
)
from inflation_ro.uncertainty import (
    apply_aci_bands_to_live_forecast,
    plot_bvar_irf,
    plot_component_contributions,
    plot_fan_chart,
    plot_grouped_shap,
    plot_scenario_comparison,
    run_causal_aci_backtest,
)

GEMINI_ROOT = Path(__file__).resolve().parents[2]


def cmd_validate_config(config_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    print(
        f"Configuratii valide! Componente BNR={len(cfg.hierarchy.bnr_components)}, "
        f"Ani ponderi={list(cfg.hierarchy.annual_ipc_weights.keys())}, "
        f"Evenimente fiscale={len(cfg.fiscal_calendar.events)}, "
        f"Reguli lag={len(cfg.publication_lags.series_lags)}."
    )
    return 0


def cmd_ingest_local(config_dir: Path, data_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    macro_dir = Path(cfg.data_sources.onedrive_macro_dir)
    processed_dir = data_dir / "processed"

    monthly_path = macro_dir / cfg.data_sources.local_files["monthly_csv"]
    daily_path = macro_dir / cfg.data_sources.local_files["daily_csv"]
    xlsx_path = macro_dir / cfg.data_sources.local_files["macro_xlsx"]

    df_m = load_onedrive_monthly(monthly_path)
    out_m = save_dataframe(df_m, processed_dir / "local_macro_monthly")
    print(f"Salvat lunar OneDrive: {out_m} (shape={df_m.shape}, {df_m.index.min()}..{df_m.index.max()})")

    _df_d, df_hf = load_onedrive_daily(daily_path)
    out_hf = save_dataframe(df_hf, processed_dir / "local_daily_hf_monthly")
    print(f"Salvat agregari zilnice->lunare: {out_hf} (shape={df_hf.shape})")

    df_q = load_onedrive_quarterly_gdp(xlsx_path)
    out_q = save_dataframe(df_q, processed_dir / "local_quarterly_gdp")
    print(f"Salvat PIB trimestrial: {out_q} (shape={df_q.shape}, {df_q.index.min()}..{df_q.index.max()})")
    return 0


def cmd_ingest_eurostat(config_dir: Path, data_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    es = cfg.data_sources.eurostat
    processed_dir = data_dir / "processed"

    hicp = fetch_hicp_monthly(
        geo=str(es["geo"]),
        coicop18_codes=list(es["hicp_coicop18_codes"]),
        unit="I25",
        since_period=str(es["since_period"]),
    )
    out_h = save_dataframe(hicp, processed_dir / "eurostat_hicp_i25")
    print(f"Salvat Eurostat HICP (I25): {out_h} (shape={hicp.shape})")

    weights = fetch_hicp_weights(
        geo=str(es["geo"]),
        coicop18_codes=list(es["hicp_coicop18_codes"]),
    )
    out_w = save_dataframe(weights, processed_dir / "eurostat_hicp_weights")
    print(f"Salvat ponderi Eurostat HICP: {out_w} (shape={weights.shape})")

    surveys = fetch_dg_ecfin_surveys(
        geo=str(es["geo"]),
        datasets=list(es["surveys_datasets"]),
        since_period=str(es["since_period"]),
    )
    out_s = save_dataframe(surveys, processed_dir / "eurostat_dg_ecfin_surveys")
    print(f"Salvat sondaje DG ECFIN: {out_s} (shape={surveys.shape})")
    return 0


def cmd_sync_gdrive_manual(config_dir: Path, data_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    subfolders = dict(cfg.data_sources.gdrive.get("subfolders", {}))
    manual_dir = data_dir / "manual"
    count = 0
    for key, dest_sub in [("date_inflatie_manual", manual_dir), ("data_eex_refinitiv", manual_dir / "energy")]:
        folder_id = subfolders.get(key)
        if not folder_id:
            continue
        for item in list_gdrive_folder(str(folder_id), max_items=100):
            name = item.get("name", "")
            mime = item.get("mimeType", "")
            if "folder" in mime or not (name.endswith(".csv") or name.endswith(".json")):
                continue
            download_gdrive_file(item["id"], dest_sub / name)
            count += 1
    print(f"Sincronizat {count} fisiere CSV/JSON in {manual_dir}.")
    return 0


def cmd_build_master_panel(data_dir: Path, offline: bool = False) -> int:
    panel, weights = build_master_panel(data_dir, fetch_online_extras=not offline)
    print(
        f"Master Panel construit: shape={panel.shape}, perioada={panel.index.min()}..{panel.index.max()}, "
        f"weights_shape={weights.shape}"
    )
    return 0


def cmd_run_benchmarks(config_dir: Path, data_dir: Path, reports_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    targets = [
        "IPC_TOTAL_INDEX",
        "CORE2_AJUSTAT_INDEX",
        "CORE_FOOD_PROC_INDEX",
        "CORE_NEIG_INDEX",
        "CORE_SERV_INDEX",
        "EXOG_LFO_INDEX",
        "EXOG_FUELS_INDEX",
        "EXOG_ENERGY_INDEX",
        "EXOG_ADMIN_INDEX",
        "EXOG_TOB_ALC_INDEX",
        "RO_HICP_INDEX",
        "IAPC_CORE_INDEX",
    ]
    models = [
        AtkesonOhanianForecaster(window=12),
        ARForecaster(max_lag=6),
        SARIMAXForecaster(maxiter=45),
        UCSVForecaster(),
    ]
    bt = PseudoRealTimeBacktester(panel=panel, configs=cfg, eval_start="2018-01", eval_end="2026-09")
    res = bt.run(target_cols=targets, models=models)

    reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path = reports_dir / "phase2_benchmarks_summary.csv"
    reg_path = reports_dir / "phase2_benchmarks_by_regime.csv"
    res.summary.to_csv(sum_path, index=False)
    res.by_regime.to_csv(reg_path, index=False)
    print(
        f"Salvat rapoarte benchmark: {sum_path} ({len(res.summary)} randuri) "
        f"si {reg_path} ({len(res.by_regime)} randuri)."
    )
    return 0


def cmd_run_econometric_backtest(config_dir: Path, data_dir: Path, reports_dir: Path) -> int:
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    ao = AtkesonOhanianForecaster(12)
    nkpc = HybridNKPCForecaster()
    bvar = BVARSVForecaster(n_draws=120)
    umidas = UMIDASForecaster()
    radfm = RADFMForecaster()
    ucsv = UCSVForecaster()
    ardl_core = ARDLECMForecaster(driver_cols=["EURRON", "RO_NET_WAGE", "EA_HICP_TOT_X_NRG_FOOD"])
    ardl_food = ARDLECMForecaster(driver_cols=["MATIF_GRAU", "EURRON", "RO_NET_WAGE", "EA_HICP_FOOD_P"])
    bridge = IPCHICPBridgeModel()

    lfo_m = LFOModel()
    fuels_m = FuelsModel()
    energy_m = EnergyScenarioModel()
    admin_m = AdministeredModel()
    tobacco_m = TobaccoAlcoholModel()

    # Rulam cele 8 subcomponente primele pentru ca BottomUp sa le agregheze automat
    targets = [
        "CORE_FOOD_PROC_INDEX",
        "CORE_NEIG_INDEX",
        "CORE_SERV_INDEX",
        "EXOG_LFO_INDEX",
        "EXOG_FUELS_INDEX",
        "EXOG_ENERGY_INDEX",
        "EXOG_ADMIN_INDEX",
        "EXOG_TOB_ALC_INDEX",
        "IPC_TOTAL_INDEX",
        "CORE2_AJUSTAT_INDEX",
        "RO_HICP_INDEX",
        "IAPC_CORE_INDEX",
    ]

    model_map = {
        "CORE_FOOD_PROC_INDEX": [ao, ardl_food, bvar],
        "CORE_NEIG_INDEX": [ao, nkpc, bvar],
        "CORE_SERV_INDEX": [ao, ucsv, nkpc, bvar],
        "EXOG_LFO_INDEX": [ao, lfo_m],
        "EXOG_FUELS_INDEX": [ao, fuels_m],
        "EXOG_ENERGY_INDEX": [ao, energy_m],
        "EXOG_ADMIN_INDEX": [ao, admin_m],
        "EXOG_TOB_ALC_INDEX": [ao, tobacco_m],
        "IPC_TOTAL_INDEX": [ao, nkpc, bvar, umidas, radfm],
        "CORE2_AJUSTAT_INDEX": [ao, ucsv, nkpc, ardl_core, bvar, radfm],
        "RO_HICP_INDEX": [ao, bridge, bvar],
        "IAPC_CORE_INDEX": [ao, bridge, nkpc],
    }

    bu_component_models = {
        "CORE_FOOD_PROC": "ARDL_ECM",
        "CORE_NEIG": "NKPC",
        "CORE_SERV": "NKPC",
        "EXOG_LFO": "EXOG_LFO_MODEL",
        "EXOG_FUELS": "EXOG_FUELS_MODEL",
        "EXOG_ENERGY": "EXOG_ENERGY_MODEL",
        "EXOG_ADMIN": "EXOG_ADMIN_MODEL",
        "EXOG_TOB_ALC": "EXOG_TOBACCO_MODEL",
    }
    bottom_up_specs = {
        "BOTTOM_UP_ECON": ("IPC_TOTAL_INDEX", list(COMPONENT_INDEX_TO_CODE.values()), bu_component_models),
        "BOTTOM_UP_CORE2": ("CORE2_AJUSTAT_INDEX", list(CORE_SUB_CODES), bu_component_models),
    }

    eval_end_str = str(panel["IPC_TOTAL_INDEX"].dropna().index[-1] - 1)
    bt = PseudoRealTimeBacktester(
        panel=panel,
        configs=cfg,
        eval_start="2018-01",
        eval_end=eval_end_str,
        weights_history=weights_hist if not weights_hist.empty else None,
    )
    res = bt.run(target_cols=targets, models=model_map, bottom_up_specs=bottom_up_specs)

    reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path = reports_dir / "phase3_econometric_summary.csv"
    reg_path = reports_dir / "phase3_econometric_by_regime.csv"
    res.summary.to_csv(sum_path, index=False)
    res.by_regime.to_csv(reg_path, index=False)
    print(
        f"Salvat rapoarte Faza 3: {sum_path} ({len(res.summary)} randuri) "
        f"si {reg_path} ({len(res.by_regime)} randuri)."
    )
    return 0


def cmd_forecast_live_phase3(config_dir: Path, data_dir: Path, reports_dir: Path, horizon: int = 24) -> int:
    """Genereaza prognoza operationala pe 24M conditionata pe curbele forward LSEG/EEX/MATIF + CFA."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    scenario_cfg = load_yaml(config_dir / "scenarios" / "baseline.yaml")

    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    # Ultima luna cu IPC_TOTAL observat
    last_ipc_period = panel["IPC_TOTAL_INDEX"].dropna().index[-1]
    last_row = panel.loc[last_ipc_period]
    fwd = load_forward_curves(
        manual_dir=data_dir / "manual",
        last_period=last_ipc_period,
        horizon=horizon,
        scenario_cfg=scenario_cfg,
        last_panel_row=last_row,
    )

    ext_index = pd.period_range(panel.index.min(), last_ipc_period + horizon + 2, freq="M")

    # Modele dedicate pe componente + agregare
    comp_specs = {
        "CORE_FOOD_PROC_INDEX": ARDLECMForecaster(
            driver_cols=["MATIF_GRAU", "EURRON", "RO_NET_WAGE", "EA_HICP_FOOD_P"]
        ),
        "CORE_NEIG_INDEX": HybridNKPCForecaster(),
        "CORE_SERV_INDEX": HybridNKPCForecaster(),
        "EXOG_LFO_INDEX": LFOModel(),
        "EXOG_FUELS_INDEX": FuelsModel(),
        "EXOG_ENERGY_INDEX": EnergyScenarioModel(),
        "EXOG_ADMIN_INDEX": AdministeredModel(),
        "EXOG_TOB_ALC_INDEX": TobaccoAlcoholModel(),
    }

    rows_out = []
    comp_fc_map: dict[str, ForecastResult] = {}
    comp_hist_map: dict[str, pd.Series] = {}

    for t_col, model in comp_specs.items():
        hist_idx = panel.loc[:last_ipc_period, t_col].dropna().astype(float)
        mom_raw = index_to_mom_log(hist_idx).dropna()
        wedge = _get_tax_wedge_for_target(ext_index, t_col, cfg)
        mom_clean = remove_first_round_tax_effects(mom_raw, wedge)
        fut_periods = pd.period_range(hist_idx.index[-1] + 1, periods=horizon, freq="M")
        fc = model.fit_predict_panel(panel.loc[: hist_idx.index[-1]], mom_clean, t_col, horizon, future_exog=fwd)
        rec = reconstruct_forecast_paths(hist_idx, fc.point, wedge.reindex(fut_periods).fillna(0.0))

        code = COMPONENT_INDEX_TO_CODE[t_col]
        comp_hist_map[code] = hist_idx
        comp_fc_map[code] = ForecastResult(model_name=model.name, point=rec["mom_total"], std=fc.std)
        for p, r in rec.iterrows():
            rows_out.append({"target": t_col, "model": model.name, "period": str(p), **r.to_dict()})

    # Bottom-Up IPC_TOTAL & CORE2_AJUSTAT + BVAR conditionat direct pe IPC_TOTAL & CORE2
    bu_ipc = aggregate_bottom_up_components(
        comp_fc_map, comp_hist_map, weights_hist, cfg.hierarchy.annual_ipc_weights,
        subset_codes=list(COMPONENT_INDEX_TO_CODE.values()), name="BOTTOM_UP_ECON"
    )
    bu_core = aggregate_bottom_up_components(
        comp_fc_map, comp_hist_map, weights_hist, cfg.hierarchy.annual_ipc_weights,
        subset_codes=list(CORE_SUB_CODES), name="BOTTOM_UP_CORE2"
    )

    for agg_col, bu_fc in [("IPC_TOTAL_INDEX", bu_ipc), ("CORE2_AJUSTAT_INDEX", bu_core)]:
        hist_agg = panel.loc[:last_ipc_period, agg_col].dropna().astype(float)
        rec_bu = reconstruct_forecast_paths(hist_agg, bu_fc.point, future_tax_wedge=None)
        for p, r in rec_bu.iterrows():
            rows_out.append({"target": agg_col, "model": bu_fc.model_name, "period": str(p), **r.to_dict()})

    # Direct BVAR-SV conditionat pe curbele forward LSEG + CFA
    bvar = BVARSVForecaster(n_draws=200)
    nkpc = HybridNKPCForecaster()
    for agg_col in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"):
        hist_agg = panel.loc[:last_ipc_period, agg_col].dropna().astype(float)
        mom_raw = index_to_mom_log(hist_agg).dropna()
        wedge = _get_tax_wedge_for_target(ext_index, agg_col, cfg)
        mom_clean = remove_first_round_tax_effects(mom_raw, wedge)
        fut_p = pd.period_range(hist_agg.index[-1] + 1, periods=horizon, freq="M")
        for m in (bvar, nkpc):
            fc = m.fit_predict_panel(panel.loc[: hist_agg.index[-1]], mom_clean, agg_col, horizon, future_exog=fwd)
            rec = reconstruct_forecast_paths(hist_agg, fc.point, wedge.reindex(fut_p).fillna(0.0))
            for p, r in rec.iterrows():
                rows_out.append({"target": agg_col, "model": m.name, "period": str(p), **r.to_dict()})

    # Bridge catre RO_HICP_INDEX (IAPC total)
    bridge = IPCHICPBridgeModel()
    hist_hicp = panel["RO_HICP_INDEX"].dropna().astype(float)
    mom_h = index_to_mom_log(hist_hicp).dropna()
    wedge_h = _get_tax_wedge_for_target(ext_index, "RO_HICP_INDEX", cfg)
    mom_h_clean = remove_first_round_tax_effects(mom_h, wedge_h)
    fut_ph = pd.period_range(hist_hicp.index[-1] + 1, periods=horizon, freq="M")
    fc_h = bridge.fit_predict_panel(
        panel.loc[: hist_hicp.index[-1]], mom_h_clean, "RO_HICP_INDEX", horizon, future_exog=fwd
    )
    rec_h = reconstruct_forecast_paths(hist_hicp, fc_h.point, wedge_h.reindex(fut_ph).fillna(0.0))
    for p, r in rec_h.iterrows():
        rows_out.append({"target": "RO_HICP_INDEX", "model": bridge.name, "period": str(p), **r.to_dict()})

    out_df = pd.DataFrame(rows_out)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "phase3_live_forecast_24m.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Prognoza live 24M salvata in {out_path} ({len(out_df)} randuri, orizont de la {last_ipc_period + 1}).")
    return 0


def cmd_run_ml_backtest(config_dir: Path, data_dir: Path, reports_dir: Path) -> int:
    """Ruleaza backtesting pseudo-real-time Faza 4 pe suita ML constransa si hibrida."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    ao = AtkesonOhanianForecaster(12)
    nkpc = HybridNKPCForecaster()
    enet = ElasticNetForecaster()
    adalasso = AdaptiveLassoForecaster()
    rf = RandomForestForecaster()
    lgbm = ConstrainedLightGBMForecaster()
    mrf = MacroRandomForestForecaster()
    resid_b = ResidualBoostingForecaster()
    qrf = QuantileRandomForestForecaster()
    qgbdt = QuantileGBDTForecaster()

    targets = [
        "IPC_TOTAL_INDEX",
        "CORE2_AJUSTAT_INDEX",
        "RO_HICP_INDEX",
        "CORE_FOOD_PROC_INDEX",
        "CORE_NEIG_INDEX",
        "CORE_SERV_INDEX",
    ]
    main_ml = [ao, nkpc, enet, adalasso, rf, lgbm, mrf, resid_b, qrf, qgbdt]
    model_map = {
        "IPC_TOTAL_INDEX": main_ml,
        "CORE2_AJUSTAT_INDEX": main_ml,
        "RO_HICP_INDEX": [ao, enet, lgbm, mrf, resid_b],
        "CORE_FOOD_PROC_INDEX": [ao, enet, lgbm, mrf],
        "CORE_NEIG_INDEX": [ao, enet, lgbm, mrf],
        "CORE_SERV_INDEX": [ao, enet, lgbm, mrf],
    }

    eval_end_str = str(panel["IPC_TOTAL_INDEX"].dropna().index[-1] - 1)
    bt = PseudoRealTimeBacktester(
        panel=panel,
        configs=cfg,
        eval_start="2018-01",
        eval_end=eval_end_str,
        weights_history=weights_hist if not weights_hist.empty else None,
    )
    # Limitarea threadpool OpenMP previne overhead-ul de sincronizare pe dataseturi macro mici (~200x20)
    with threadpool_limits(limits=1):
        res = bt.run(target_cols=targets, models=model_map)

    reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path = reports_dir / "phase4_ml_summary.csv"
    reg_path = reports_dir / "phase4_ml_by_regime.csv"
    res.summary.to_csv(sum_path, index=False)
    res.by_regime.to_csv(reg_path, index=False)

    # Evaluare calibrare cuantile (Pinball Loss + Acoperire 80% & 90%) pentru QRF si QGBDT
    q_rows = []
    preds_df = res.predictions
    if "yoy_q50" in preds_df.columns:
        q_df = preds_df[
            preds_df["yoy_q50"].notna() & preds_df["target"].isin(["IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"])
        ]
        for (tgt, mdl, h_val), grp in q_df.groupby(["target", "model", "horizon"]):
            yt = grp["yoy_true"].to_numpy(dtype=float)
            q05 = grp["yoy_q05"].to_numpy(dtype=float)
            q10 = grp["yoy_q10"].to_numpy(dtype=float)
            q50 = grp["yoy_q50"].to_numpy(dtype=float)
            q90 = grp["yoy_q90"].to_numpy(dtype=float)
            q95 = grp["yoy_q95"].to_numpy(dtype=float)
            q_rows.append(
                {
                    "target": tgt,
                    "model": mdl,
                    "horizon": int(h_val),
                    "n_obs": int(len(grp)),
                    "pinball_q10": pinball_loss(yt, q10, 0.10),
                    "pinball_q50": pinball_loss(yt, q50, 0.50),
                    "pinball_q90": pinball_loss(yt, q90, 0.90),
                    "cov_80_pct": float(np.mean((yt >= q10) & (yt <= q90)) * 100.0),
                    "cov_90_pct": float(np.mean((yt >= q05) & (yt <= q95)) * 100.0),
                    "width_80_pp": float(np.mean(q90 - q10)),
                    "width_90_pp": float(np.mean(q95 - q05)),
                }
            )
    q_path = reports_dir / "phase4_ml_quantiles_eval.csv"
    pd.DataFrame(q_rows).to_csv(q_path, index=False)
    print(
        f"Salvat rapoarte Faza 4: {sum_path} ({len(res.summary)} randuri), "
        f"{reg_path} ({len(res.by_regime)} randuri), {q_path} ({len(q_rows)} randuri)."
    )
    return 0


def cmd_forecast_live_phase4(config_dir: Path, data_dir: Path, reports_dir: Path, horizon: int = 24) -> int:
    """Genereaza prognoza operationala ML + cuantile pe 24M conditionata pe curbele forward."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    scenario_cfg = load_yaml(config_dir / "scenarios" / "baseline.yaml")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    last_ipc_period = panel["IPC_TOTAL_INDEX"].dropna().index[-1]
    fwd = load_forward_curves(
        manual_dir=data_dir / "manual",
        last_period=last_ipc_period,
        horizon=horizon,
        scenario_cfg=scenario_cfg,
        last_panel_row=panel.loc[last_ipc_period],
    )
    ext_index = pd.period_range(panel.index.min(), last_ipc_period + horizon + 2, freq="M")

    ml_models = [
        ElasticNetForecaster(),
        ConstrainedLightGBMForecaster(),
        MacroRandomForestForecaster(),
        ResidualBoostingForecaster(),
        QuantileRandomForestForecaster(),
        QuantileGBDTForecaster(),
    ]
    rows_out = []
    with threadpool_limits(limits=1):
        for t_col in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "RO_HICP_INDEX"):
            if t_col not in panel.columns:
                continue
            hist_idx = panel[t_col].dropna().astype(float)
            mom_raw = index_to_mom_log(hist_idx).dropna()
            wedge = _get_tax_wedge_for_target(ext_index, t_col, cfg)
            mom_clean = remove_first_round_tax_effects(mom_raw, wedge)
            fut_periods = pd.period_range(hist_idx.index[-1] + 1, periods=horizon, freq="M")
            fut_wedge = wedge.reindex(fut_periods).fillna(0.0)

            for m in ml_models:
                fc = m.fit_predict_panel(
                    panel.loc[: hist_idx.index[-1]], mom_clean, t_col, horizon, future_exog=fwd
                )
                rec = reconstruct_forecast_paths(hist_idx, fc.point, fut_wedge)
                q_yoy_cols = {}
                if fc.quantiles is not None:
                    for q_tau in fc.quantiles.columns:
                        q_rec = reconstruct_forecast_paths(hist_idx, fc.quantiles[q_tau], fut_wedge)
                        q_yoy_cols[f"yoy_q{int(round(float(q_tau) * 100)):02d}"] = q_rec["yoy"]

                for p, r in rec.iterrows():
                    row = {"target": t_col, "model": m.name, "period": str(p), **r.to_dict()}
                    for qk, qs in q_yoy_cols.items():
                        row[qk] = float(qs.loc[p])
                    rows_out.append(row)

    out_df = pd.DataFrame(rows_out)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "phase4_live_forecast_24m.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Prognoza live Faza 4 salvata in {out_path} ({len(out_df)} randuri).")
    return 0


def _compute_phase5_statistical_tests(
    all_preds: pd.DataFrame,
    targets: tuple[str, ...],
    horizons: tuple[int, ...] = (1, 3, 6, 12, 18, 24),
) -> pd.DataFrame:
    """Ruleaza DM-HLN, Giacomini-White, Mincer-Zarnowitz, Pesaran-Timmermann, MCS 90% si PIT."""
    stat_rows = []
    for t_col in targets:
        t_df = all_preds[all_preds["target"] == t_col]
        if t_df.empty:
            continue
        for h_val in horizons:
            gh = t_df[t_df["horizon"] == h_val].copy()
            if gh.empty:
                continue
            gh["origin_p"] = pd.PeriodIndex(gh["origin"], freq="M")
            gh = gh.sort_values("origin_p")

            piv_p = gh.pivot_table(index="origin_p", columns="model", values="yoy_pred", aggfunc="mean")
            piv_s = gh.pivot_table(index="origin_p", columns="model", values="yoy_std", aggfunc="mean")
            meta = gh.drop_duplicates("origin_p").set_index("origin_p")[["yoy_true", "yoy_origin"]]

            # MCS pe toate modelele cu acoperire comuna (pastram modelele cu >= 80% observatii comune)
            min_cov = max(12, int(0.8 * len(piv_p)))
            cand_cols = [c for c in piv_p.columns if piv_p[c].notna().sum() >= min_cov]
            loss_df = pd.DataFrame(index=piv_p.index)
            for c in cand_cols:
                loss_df[c] = (meta["yoy_true"] - piv_p[c]) ** 2
            loss_df = loss_df.dropna()

            if len(loss_df) >= 12 and len(cand_cols) >= 2:
                mcs_res = model_confidence_set(loss_df, alpha=0.10, n_boot=600, seed=42)
            else:
                mcs_res = None

            ao_series = piv_p["AO_12M"] if "AO_12M" in piv_p.columns else None
            for m_name in piv_p.columns:
                common = piv_p[m_name].notna() & meta["yoy_true"].notna()
                if common.sum() < 12:
                    continue
                yt = meta.loc[common, "yoy_true"].to_numpy(dtype=float)
                yo = meta.loc[common, "yoy_origin"].to_numpy(dtype=float)
                yp = piv_p.loc[common, m_name].to_numpy(dtype=float)
                ys = (
                    piv_s.loc[common, m_name].to_numpy(dtype=float)
                    if m_name in piv_s.columns
                    else np.full_like(yp, 1.0)
                )

                mz = mincer_zarnowitz_test(yt, yp, h_val)
                pt = pesaran_timmermann_test(yt, yp, yo)
                pit = pit_calibration_diagnostics(yt, yp, ys)

                if ao_series is not None and m_name != "AO_12M":
                    c_ao = common & ao_series.notna()
                    dm = diebold_mariano_hln(
                        meta.loc[c_ao, "yoy_true"].to_numpy(dtype=float),
                        piv_p.loc[c_ao, m_name].to_numpy(dtype=float),
                        ao_series.loc[c_ao].to_numpy(dtype=float),
                        horizon=h_val,
                    )
                    gw = giacomini_white_test(
                        meta.loc[c_ao, "yoy_true"].to_numpy(dtype=float),
                        piv_p.loc[c_ao, m_name].to_numpy(dtype=float),
                        ao_series.loc[c_ao].to_numpy(dtype=float),
                        horizon=h_val,
                    )
                else:
                    dm = diebold_mariano_hln(yt, yp, yp, h_val)
                    gw = giacomini_white_test(yt, yp, yp, h_val)

                mcs_p = float(mcs_res.pvalues.get(m_name, np.nan)) if mcs_res is not None else np.nan
                in_mcs = bool(m_name in mcs_res.included_models) if mcs_res is not None else False

                stat_rows.append(
                    {
                        "target": t_col,
                        "horizon": int(h_val),
                        "model": m_name,
                        "n_obs": int(common.sum()),
                        "dm_stat_vs_ao": dm.stat,
                        "dm_pval_vs_ao": dm.p_value,
                        "gw_stat_vs_ao": gw.wald_stat,
                        "gw_pval_vs_ao": gw.p_value,
                        "mz_alpha": mz.alpha,
                        "mz_beta": mz.beta,
                        "mz_pval": mz.p_value,
                        "pt_stat": pt.stat,
                        "pt_pval": pt.p_value,
                        "pt_hit_rate": pt.hit_rate,
                        "pit_mean": pit.mean_pit,
                        "pit_std": pit.std_pit,
                        "pit_ks_pval": pit.ks_pvalue,
                        "crps": pit.crps,
                        "lps": pit.lps,
                        "mcs_pval": mcs_p,
                        "in_mcs_90": in_mcs,
                    }
                )
    return pd.DataFrame(stat_rows)


def cmd_run_phase5_ensemble(config_dir: Path, data_dir: Path, reports_dir: Path) -> int:
    """Ruleaza backtest-ul unificat Faza 5: Ensemble + MinT-Shrink + Teste Statistice."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    ao = AtkesonOhanianForecaster(12)
    ucsv = UCSVForecaster()
    serv_wage = ServicesWageNKPCForecaster()
    nkpc = HybridNKPCForecaster()
    ardl_food = ARDLECMForecaster(driver_cols=["MATIF_GRAU", "EURRON", "RO_NET_WAGE", "EA_HICP_FOOD_P"])
    ardl_core = ARDLECMForecaster(driver_cols=["EURRON", "RO_NET_WAGE", "RO_IPI_INDEX", "EA_HICP_TOT_X_NRG_FOOD"])
    bvar = BVARSVForecaster(n_draws=120)
    umidas = UMIDASForecaster()
    radfm = RADFMForecaster()
    lfo_m = LFOModel()
    fuels_m = FuelsModel()
    energy_m = EnergyScenarioModel()
    admin_m = AdministeredModel()
    bridge = IPCHICPBridgeModel()

    adalasso = AdaptiveLassoForecaster()
    enet = ElasticNetForecaster()
    lgbm = ConstrainedLightGBMForecaster()
    mrf = MacroRandomForestForecaster()
    resid_b = ResidualBoostingForecaster()

    targets = [
        "CORE_FOOD_PROC_INDEX",
        "CORE_NEIG_INDEX",
        "CORE_SERV_INDEX",
        "EXOG_LFO_INDEX",
        "EXOG_FUELS_INDEX",
        "EXOG_ENERGY_INDEX",
        "EXOG_ADMIN_INDEX",
        "EXOG_TOB_ALC_INDEX",
        "IPC_TOTAL_INDEX",
        "CORE2_AJUSTAT_INDEX",
        "RO_HICP_INDEX",
    ]
    model_map = {
        "CORE_FOOD_PROC_INDEX": [ardl_food],
        "CORE_NEIG_INDEX": [nkpc],
        "CORE_SERV_INDEX": [serv_wage, ucsv, ao],
        "EXOG_LFO_INDEX": [lfo_m],
        "EXOG_FUELS_INDEX": [fuels_m],
        "EXOG_ENERGY_INDEX": [energy_m],
        "EXOG_ADMIN_INDEX": [admin_m],
        "EXOG_TOB_ALC_INDEX": [ao],
        "IPC_TOTAL_INDEX": [ao, nkpc, bvar, radfm, umidas, adalasso, enet, lgbm, mrf, resid_b],
        "CORE2_AJUSTAT_INDEX": [ao, ucsv, nkpc, ardl_core, bvar, adalasso, lgbm, resid_b],
        "RO_HICP_INDEX": [ao, bridge, bvar, enet, resid_b],
    }
    bu_comp_models = {
        "CORE_FOOD_PROC": "ARDL_ECM",
        "CORE_NEIG": "NKPC",
        "CORE_SERV": "SERVICES_WAGE_NKPC",
        "EXOG_LFO": "EXOG_LFO_MODEL",
        "EXOG_FUELS": "EXOG_FUELS_MODEL",
        "EXOG_ENERGY": "EXOG_ENERGY_MODEL",
        "EXOG_ADMIN": "EXOG_ADMIN_MODEL",
        "EXOG_TOB_ALC": "AO_12M",
    }
    bottom_up_specs = {
        "BOTTOM_UP_ECON": ("IPC_TOTAL_INDEX", list(COMPONENT_INDEX_TO_CODE.values()), bu_comp_models),
        "BOTTOM_UP_CORE2": ("CORE2_AJUSTAT_INDEX", list(CORE_SUB_CODES), bu_comp_models),
    }

    eval_end_str = str(panel["IPC_TOTAL_INDEX"].dropna().index[-1] - 1)
    bt = PseudoRealTimeBacktester(
        panel=panel,
        configs=cfg,
        eval_start="2018-01",
        eval_end=eval_end_str,
        weights_history=weights_hist if not weights_hist.empty else None,
    )
    with threadpool_limits(limits=1):
        res_base = bt.run(target_cols=targets, models=model_map, bottom_up_specs=bottom_up_specs)

    base_preds = res_base.predictions
    ens_frames = []
    agg_targets = ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "RO_HICP_INDEX")

    for t_col in agg_targets:
        sub_models = base_preds[base_preds["target"] == t_col]["model"].unique().tolist()
        cands = [m for m in sub_models if m != "AO_12M"]
        if not cands:
            continue
        ens_frames.append(combine_equal_trimmed(base_preds, t_col, cands, trim_k=0, name="ENS_EQUAL"))
        ens_frames.append(
            combine_inverse_rmse(base_preds, t_col, cands, window=36, min_obs=12, name="ENS_INV_RMSE")
        )
        ens_frames.append(combine_horizon_blend(base_preds, t_col, cands, name="ENS_HORIZON_BLEND"))
        dma_df, _ = combine_dma(base_preds, t_col, cands, forgetting_factor=0.95, name="ENS_DMA")
        ens_frames.append(dma_df)
        stk_df, _ = combine_convex_stacking(base_preds, t_col, cands, ridge_lambda=0.25, name="ENS_CONVEX_STACK")
        ens_frames.append(stk_df)
        pool_df, _ = combine_prediction_pool(base_preds, t_col, cands, ridge_lambda=0.05, name="ENS_PRED_POOL")
        ens_frames.append(pool_df)

    ens_all_df = pd.concat([df for df in ens_frames if not df.empty], ignore_index=True)

    # MinT-Shrink Reconciliation: agregam ENS_HORIZON_BLEND pe IPC_TOTAL & CORE2 + 8 componente
    hb_upper = ens_all_df[
        (ens_all_df["model"] == "ENS_HORIZON_BLEND")
        & (ens_all_df["target"].isin(["IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"]))
    ]
    comp_parts = [
        base_preds[(base_preds["target"] == NODE_TO_INDEX_COL[code]) & (base_preds["model"] == m_name)]
        for code, m_name in bu_comp_models.items()
    ]
    mint_input = pd.concat([hb_upper] + comp_parts, ignore_index=True)
    comp_hist_full = {
        code: panel[NODE_TO_INDEX_COL[code]].dropna().astype(float)
        for code in BOTTOM_CODES
        if NODE_TO_INDEX_COL[code] in panel.columns
    }
    rec_df, audit_df = reconcile_hierarchy_dataframe(
        base_df=mint_input,
        residual_history_df=mint_input,
        weights_history=weights_hist if not weights_hist.empty else None,
        fallback_weights=cfg.hierarchy.annual_ipc_weights,
        comp_hist_indices=comp_hist_full,
        reconciled_model_name="ENS_MINT_RECONCILED",
    )

    rec_upper = (
        rec_df[rec_df["target"].isin(["IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"])]
        if not rec_df.empty
        else rec_df
    )
    all_preds = pd.concat([base_preds, ens_all_df, rec_upper], ignore_index=True)

    summary = _aggregate_metrics(all_preds, ["target", "model", "horizon"])
    by_regime = _aggregate_metrics(all_preds, ["target", "regime", "model", "horizon"])
    stat_tests = _compute_phase5_statistical_tests(all_preds, targets=agg_targets)

    # Salvam predictiile OOS complete pentru Faza 6 (Conformal ACI) + rapoartele Faza 5
    oos_path = data_dir / "processed" / "phase5_oos_predictions.parquet"
    all_preds.to_parquet(oos_path, index=False)

    reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path = reports_dir / "phase5_ensemble_summary.csv"
    reg_path = reports_dir / "phase5_ensemble_by_regime.csv"
    stat_path = reports_dir / "phase5_statistical_tests.csv"
    aud_path = reports_dir / "phase5_mint_coherence_audit.csv"

    summary.to_csv(sum_path, index=False)
    by_regime.to_csv(reg_path, index=False)
    stat_tests.to_csv(stat_path, index=False)
    audit_df.to_csv(aud_path, index=False)
    max_post = float(audit_df["post_coherence_err_pp"].max()) if not audit_df.empty else 0.0
    print(
        f"Salvat rapoarte Faza 5: {sum_path} ({len(summary)} randuri), {stat_path} ({len(stat_tests)} randuri), "
        f"MinT max post-coherence err={max_post:.2e} pp."
    )
    return 0


def _generate_live_reconciled_df(
    cfg,
    panel: pd.DataFrame,
    weights_hist: pd.DataFrame,
    scenario_cfg: dict,
    data_dir: Path,
    horizon: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Period, list[float]]:
    """Construieste prognoza live 24M pe 10 noduri + RO_HICP cu reconciliere MinT-Shrink."""
    last_ipc_period = panel["IPC_TOTAL_INDEX"].dropna().index[-1]
    fwd = load_forward_curves(
        manual_dir=data_dir / "manual",
        last_period=last_ipc_period,
        horizon=horizon,
        scenario_cfg=scenario_cfg,
        last_panel_row=panel.loc[last_ipc_period],
    )
    ext_index = pd.period_range(panel.index.min(), last_ipc_period + horizon + 2, freq="M")

    # 1. Prognoze pe cele 8 componente BNR
    comp_specs = {
        "CORE_FOOD_PROC": ARDLECMForecaster(driver_cols=["MATIF_GRAU", "EURRON", "RO_NET_WAGE", "EA_HICP_FOOD_P"]),
        "CORE_NEIG": HybridNKPCForecaster(),
        "CORE_SERV": ServicesWageNKPCForecaster(),
        "EXOG_LFO": LFOModel(),
        "EXOG_FUELS": FuelsModel(),
        "EXOG_ENERGY": EnergyScenarioModel(),
        "EXOG_ADMIN": AdministeredModel(),
        "EXOG_TOB_ALC": AtkesonOhanianForecaster(12),
    }

    comp_mom_total: dict[str, pd.Series] = {}
    comp_std: dict[str, pd.Series] = {}
    comp_hist_map: dict[str, pd.Series] = {}
    fut_periods_ipc = pd.period_range(last_ipc_period + 1, periods=horizon, freq="M")

    with threadpool_limits(limits=1):
        for code, model in comp_specs.items():
            t_col = NODE_TO_INDEX_COL[code]
            hist_idx = panel.loc[:last_ipc_period, t_col].dropna().astype(float)
            mom_raw = index_to_mom_log(hist_idx).dropna()
            wedge = _get_tax_wedge_for_target(ext_index, t_col, cfg)
            mom_clean = remove_first_round_tax_effects(mom_raw, wedge)
            if isinstance(model, BaseBenchmarkForecaster):
                fc = model.fit_predict(mom_clean, horizon=horizon)
            else:
                fc = model.fit_predict_panel(panel.loc[: hist_idx.index[-1]], mom_clean, t_col, horizon, fwd)
            rec = reconstruct_forecast_paths(hist_idx, fc.point, wedge.reindex(fut_periods_ipc).fillna(0.0))
            comp_hist_map[code] = hist_idx
            comp_mom_total[code] = rec["mom_total"].reindex(fut_periods_ipc)
            comp_std[code] = (
                fc.std.reindex(fut_periods_ipc).fillna(0.4)
                if fc.std is not None
                else pd.Series(0.4, index=fut_periods_ipc)
            )

        oos_path = data_dir / "processed" / "phase5_oos_predictions.parquet"
        oos_df = pd.read_parquet(oos_path) if oos_path.exists() else pd.DataFrame()

        upper_models = {
            "IPC_TOTAL_INDEX": [
                HybridNKPCForecaster(),
                BVARSVForecaster(n_draws=200),
                RADFMForecaster(),
                UMIDASForecaster(),
                AdaptiveLassoForecaster(),
                ElasticNetForecaster(),
                ConstrainedLightGBMForecaster(),
                MacroRandomForestForecaster(),
                ResidualBoostingForecaster(),
            ],
            "CORE2_AJUSTAT_INDEX": [
                UCSVForecaster(),
                HybridNKPCForecaster(),
                ARDLECMForecaster(driver_cols=["EURRON", "RO_NET_WAGE", "RO_IPI_INDEX", "EA_HICP_TOT_X_NRG_FOOD"]),
                BVARSVForecaster(n_draws=200),
                AdaptiveLassoForecaster(),
                ConstrainedLightGBMForecaster(),
                ResidualBoostingForecaster(),
            ],
            "RO_HICP_INDEX": [
                IPCHICPBridgeModel(),
                BVARSVForecaster(n_draws=200),
                ElasticNetForecaster(),
                ResidualBoostingForecaster(),
            ],
        }

        upper_blend_mom: dict[str, pd.Series] = {}
        upper_blend_std: dict[str, pd.Series] = {}
        rows_out = []

        for t_col, models in upper_models.items():
            hist_idx = panel[t_col].dropna().astype(float)
            mom_raw = index_to_mom_log(hist_idx).dropna()
            wedge = _get_tax_wedge_for_target(ext_index, t_col, cfg)
            mom_clean = remove_first_round_tax_effects(mom_raw, wedge)
            fut_p = pd.period_range(hist_idx.index[-1] + 1, periods=horizon, freq="M")
            fut_wedge = wedge.reindex(fut_p).fillna(0.0)

            model_mom_df = pd.DataFrame(index=fut_p)
            model_std_df = pd.DataFrame(index=fut_p)

            for m in models:
                if isinstance(m, UCSVForecaster):
                    fc = m.fit_predict(mom_clean, horizon=horizon)
                else:
                    fc = m.fit_predict_panel(panel.loc[: hist_idx.index[-1]], mom_clean, t_col, horizon, fwd)
                rec = reconstruct_forecast_paths(hist_idx, fc.point, fut_wedge)
                model_mom_df[m.name] = rec["mom_total"]
                model_std_df[m.name] = (
                    fc.std.reindex(fut_p).fillna(0.35) if fc.std is not None else pd.Series(0.35, index=fut_p)
                )
                for p, r in rec.iterrows():
                    rows_out.append({"target": t_col, "model": m.name, "period": str(p), **r.to_dict()})

            avail_names = list(model_mom_df.columns)
            hb_mom = np.zeros(horizon, dtype=float)
            hb_sd = np.zeros(horizon, dtype=float)
            stk_mom = np.zeros(horizon, dtype=float)

            for h_idx, p in enumerate(fut_p):
                h_step = h_idx + 1
                w_hb = horizon_blend_weights(h_step, avail_names)
                w_vec = np.asarray([w_hb[n] for n in avail_names], dtype=float)
                mus = model_mom_df.loc[p, avail_names].to_numpy(dtype=float)
                sds = model_std_df.loc[p, avail_names].to_numpy(dtype=float)
                mu_c = float(np.dot(w_vec, mus))
                hb_mom[h_idx] = mu_c
                hb_sd[h_idx] = float(np.sqrt(max(np.dot(w_vec, sds**2 + (mus - mu_c) ** 2), 1e-6)))

                if not oos_df.empty:
                    h_avail = sorted(oos_df["horizon"].unique())
                    h_match = min(h_avail, key=lambda x: abs(x - h_step))
                    sub_h = oos_df[(oos_df["target"] == t_col) & (oos_df["horizon"] == h_match)]
                    piv = sub_h.pivot_table(index="origin", columns="model", values="yoy_pred")
                    y_tr = sub_h.drop_duplicates("origin").set_index("origin")["yoy_true"]
                    cols_ok = [c for c in avail_names if c in piv.columns]
                    if len(cols_ok) >= 2:
                        Y_m = piv[cols_ok].dropna()
                        y_v = y_tr.reindex(Y_m.index).dropna()
                        idx_c = Y_m.index.intersection(y_v.index)
                        w_s = fit_convex_stacking_weights(
                            Y_m.loc[idx_c].to_numpy(dtype=float), y_v.loc[idx_c].to_numpy(dtype=float)
                        )
                        stk_mom[h_idx] = float(np.dot(w_s, model_mom_df.loc[p, cols_ok].to_numpy(dtype=float)))
                    else:
                        stk_mom[h_idx] = mu_c
                else:
                    stk_mom[h_idx] = mu_c

            hb_s = pd.Series(hb_mom, index=fut_p)
            hb_sd_s = pd.Series(hb_sd, index=fut_p)
            upper_blend_mom[t_col] = hb_s
            upper_blend_std[t_col] = hb_sd_s

            rec_hb = reconstruct_forecast_paths(hist_idx, hb_s, future_tax_wedge=None)
            rec_stk = reconstruct_forecast_paths(hist_idx, pd.Series(stk_mom, index=fut_p), future_tax_wedge=None)
            for p, r in rec_hb.iterrows():
                rows_out.append({"target": t_col, "model": "ENS_HORIZON_BLEND", "period": str(p), **r.to_dict()})
            for p, r in rec_stk.iterrows():
                rows_out.append({"target": t_col, "model": "ENS_CONVEX_STACK", "period": str(p), **r.to_dict()})

    # 3. Reconciliere MinT-Shrink pe ratele lunare MoM totale
    W_mint = None
    if not oos_df.empty:
        hier_cols = [NODE_TO_INDEX_COL[n] for n in HIERARCHY_NODES]
        sub_h1 = oos_df[(oos_df["horizon"] == 1) & (oos_df["target"].isin(hier_cols))].copy()
        sub_h1["node"] = sub_h1["target"].map({v: k for k, v in NODE_TO_INDEX_COL.items()})
        sub_h1["err"] = sub_h1["yoy_true"] - sub_h1["yoy_pred"]
        r_piv = sub_h1.pivot_table(index="origin", columns="node", values="err", aggfunc="mean")
        if all(n in r_piv.columns for n in HIERARCHY_NODES):
            r_mat = r_piv[HIERARCHY_NODES].dropna().to_numpy(dtype=float)
            if len(r_mat) >= 12:
                W_mint = schafer_strimmer_shrinkage_cov(r_mat)

    rec_mom_nodes: dict[str, list[float]] = {n: [] for n in HIERARCHY_NODES}
    pre_errs, post_errs = [], []
    for p in fut_periods_ipc:
        y_hat = np.array(
            [
                float(upper_blend_mom["IPC_TOTAL_INDEX"].loc[p]),
                float(upper_blend_mom["CORE2_AJUSTAT_INDEX"].loc[p]),
            ]
            + [float(comp_mom_total[c].loc[p]) for c in BOTTOM_CODES],
            dtype=float,
        )
        w_map = resolve_weights_for_year(
            p.year,
            weights_hist if not weights_hist.empty else None,
            cfg.hierarchy.annual_ipc_weights,
            comp_hist_map,
        )
        S, _ = build_summing_matrix(w_map, include_ins_groups=False)
        if W_mint is not None:
            W_use = W_mint
        else:
            sd_vec = np.array(
                [
                    float(upper_blend_std["IPC_TOTAL_INDEX"].loc[p]),
                    float(upper_blend_std["CORE2_AJUSTAT_INDEX"].loc[p]),
                ]
                + [float(comp_std[c].loc[p]) for c in BOTTOM_CODES],
                dtype=float,
            )
            W_use = np.diag(np.maximum(sd_vec, 0.08) ** 2)

        y_tilde, _ = mint_reconcile(y_hat, S, W_use)
        pre_errs.append(check_coherence_error(y_hat, S))
        post_errs.append(check_coherence_error(y_tilde, S))
        for i_n, n_name in enumerate(HIERARCHY_NODES):
            rec_mom_nodes[n_name].append(float(y_tilde[i_n]))

    for n_name in HIERARCHY_NODES:
        t_col = NODE_TO_INDEX_COL[n_name]
        hist_idx = panel.loc[:last_ipc_period, t_col].dropna().astype(float)
        rec_m = reconstruct_forecast_paths(
            hist_idx, pd.Series(rec_mom_nodes[n_name], index=fut_periods_ipc), future_tax_wedge=None
        )
        for idx_r, (p, r) in enumerate(rec_m.iterrows()):
            rows_out.append(
                {
                    "target": t_col,
                    "model": "ENS_MINT_RECONCILED",
                    "period": str(p),
                    **r.to_dict(),
                    "pre_coherence_err_pp": pre_errs[idx_r],
                    "post_coherence_err_pp": post_errs[idx_r],
                }
            )

    return pd.DataFrame(rows_out), fwd, last_ipc_period, post_errs


def cmd_forecast_live_phase5(config_dir: Path, data_dir: Path, reports_dir: Path, horizon: int = 24) -> int:
    """Genereaza prognoza operationala reconciliata MinT-Shrink pe 24M."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    scenario_cfg = load_yaml(config_dir / "scenarios" / "baseline.yaml")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    out_df, _fwd, _last_p, post_errs = _generate_live_reconciled_df(
        cfg, panel, weights_hist, scenario_cfg, data_dir, horizon=horizon
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "phase5_live_reconciled_24m.csv"
    out_df.to_csv(out_path, index=False)
    print(
        f"Prognoza live reconciliata Faza 5 salvata in {out_path} ({len(out_df)} randuri, "
        f"max post-coherence err={max(post_errs):.2e} pp)."
    )
    return 0


def cmd_run_monthly(
    config_dir: Path,
    data_dir: Path,
    reports_dir: Path,
    as_of: str | None = None,
    scenario: str = "baseline",
    horizon: int = 24,
    recompute_backtest: bool = False,
) -> int:
    """Pipeline operational complet Faza 6: Ragged-Edge, MinT, ACI Fan Charts si Explicabilitate."""
    t0 = time.perf_counter()
    cfg = load_and_validate_configs(config_dir)
    scenario_path = config_dir / "scenarios" / f"{scenario}.yaml"
    if not scenario_path.exists():
        raise FileNotFoundError(f"Scenariul `{scenario}` nu exista in {scenario_path}.")
    scenario_cfg = load_yaml(scenario_path)

    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    if as_of:
        as_of_ts = pd.Timestamp(as_of)
        max_p = as_of_ts.to_period("M")
        masked_panel = RaggedEdgeAligner(cfg.publication_lags).mask_future_releases(panel.loc[:max_p], as_of_ts)
        as_of_str = str(as_of_ts.date())
    else:
        masked_panel = panel.copy()
        as_of_str = str(masked_panel["IPC_TOTAL_INDEX"].dropna().index[-1])

    oos_path = data_dir / "processed" / "phase5_oos_predictions.parquet"
    if recompute_backtest or not oos_path.exists():
        cmd_run_phase5_ensemble(config_dir, data_dir, reports_dir)
    oos_df = pd.read_parquet(oos_path)

    live_df, fwd, last_ipc_period, post_errs = _generate_live_reconciled_df(
        cfg, masked_panel, weights_hist, scenario_cfg, data_dir, horizon=horizon
    )

    # 1. Calibrare Adaptive Conformal Inference (ACI) pe OOS & construire benzi 50/80/90%
    aci_summaries = []
    fan_frames = []
    specs_fan = [
        ("IPC_TOTAL_INDEX", "ENS_MINT_RECONCILED", "ENS_HORIZON_BLEND"),
        ("CORE2_AJUSTAT_INDEX", "ENS_MINT_RECONCILED", "ENS_HORIZON_BLEND"),
        ("RO_HICP_INDEX", "ENS_HORIZON_BLEND", "ENS_HORIZON_BLEND"),
    ]
    for tgt, live_m, cal_m in specs_fan:
        _p_aci, s_aci = run_causal_aci_backtest(oos_df, tgt, cal_m)
        if not s_aci.empty:
            aci_summaries.append(s_aci)
        fan_t = apply_aci_bands_to_live_forecast(
            live_df, s_aci if not s_aci.empty else pd.DataFrame(), tgt, live_m, cal_m
        )
        if not fan_t.empty:
            fan_frames.append(fan_t)

    aci_summary_df = pd.concat(aci_summaries, ignore_index=True) if aci_summaries else pd.DataFrame()
    fan_df = pd.concat(fan_frames, ignore_index=True) if fan_frames else pd.DataFrame()

    # 2. Explicabilitate pe 3 niveluri
    contrib_df = compute_component_contributions(
        live_df,
        masked_panel,
        weights_hist if not weights_hist.empty else None,
        cfg.hierarchy.annual_ipc_weights,
        model_name="ENS_MINT_RECONCILED",
    )

    ext_index = pd.period_range(masked_panel.index.min(), last_ipc_period + horizon + 2, freq="M")
    ipc_hist = masked_panel.loc[:last_ipc_period, "IPC_TOTAL_INDEX"].dropna().astype(float)
    ipc_wedge = _get_tax_wedge_for_target(ext_index, "IPC_TOTAL_INDEX", cfg)
    ipc_mom_clean = remove_first_round_tax_effects(index_to_mom_log(ipc_hist).dropna(), ipc_wedge)

    with threadpool_limits(limits=1):
        shap_df = compute_grouped_shap_drivers(
            masked_panel.loc[:last_ipc_period],
            ipc_mom_clean,
            target_col="IPC_TOTAL_INDEX",
            horizons=(3, 12, 24),
            future_exog=fwd,
        )
    irf_df, hd_df = compute_bvar_irf_and_hd(
        masked_panel.loc[:last_ipc_period],
        ipc_mom_clean,
        target_col="IPC_TOTAL_INDEX",
        horizon=horizon,
        hd_months=36,
    )

    # 3. Salvare CSV + Grafice PNG + Excel + Raport Executiv Markdown
    reports_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = reports_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if scenario == "baseline" else f"_{scenario}"

    aci_summary_df.to_csv(reports_dir / f"phase6_aci_coverage_eval{suffix}.csv", index=False)
    fan_df.to_csv(reports_dir / f"phase6_fan_chart_24m{suffix}.csv", index=False)
    contrib_df.to_csv(reports_dir / f"phase6_component_contributions{suffix}.csv", index=False)
    shap_df.to_csv(reports_dir / f"phase6_grouped_shap{suffix}.csv", index=False)
    irf_df.to_csv(reports_dir / f"phase6_bvar_irf{suffix}.csv", index=False)
    hd_df.to_csv(reports_dir / f"phase6_bvar_hd{suffix}.csv", index=False)

    bnr_t = float(scenario_cfg.get("target_band", {}).get("bnr_target_pct", 2.5))
    bnr_tol = float(scenario_cfg.get("target_band", {}).get("tolerance_pp", 1.0))
    chart_paths = {}
    for tgt, lbl, stem in [
        ("IPC_TOTAL_INDEX", "Fan Chart IPC Total", "fan_chart_ipc_total"),
        ("CORE2_AJUSTAT_INDEX", "Fan Chart CORE2 Ajustat", "fan_chart_core2"),
        ("RO_HICP_INDEX", "Fan Chart IAPC Armonizat", "fan_chart_ro_hicp"),
    ]:
        f_sub = fan_df[fan_df["target"] == tgt]
        if not f_sub.empty and tgt in masked_panel.columns:
            hist_yoy = index_to_yoy(masked_panel[tgt].dropna().astype(float)).dropna()
            chart_paths[lbl] = plot_fan_chart(
                hist_yoy,
                f_sub,
                f"{lbl} — Romania ({scenario}, as-of {as_of_str})",
                charts_dir / f"{stem}{suffix}.png",
                bnr_target=bnr_t,
                tolerance=bnr_tol,
            )

    if not contrib_df.empty:
        chart_paths["Decompozitie Componente IPC"] = plot_component_contributions(
            contrib_df, charts_dir / f"component_contributions_24m{suffix}.png"
        )
    if not shap_df.empty:
        chart_paths["Grouped SHAP 7 Blocuri (12M)"] = plot_grouped_shap(
            shap_df, charts_dir / f"grouped_shap_12m{suffix}.png", horizon=12
        )
    if not irf_df.empty:
        chart_paths["BVAR-SV Impulse Responses"] = plot_bvar_irf(
            irf_df, charts_dir / f"bvar_irf_shocks{suffix}.png"
        )

    excel_path = export_executive_excel(
        reports_dir / f"Inflatie_Romania_Raport_Operational_{scenario}.xlsx",
        {
            "FanCharts_24M": fan_df,
            "Reconciliat_10Noduri": live_df[live_df["model"] == "ENS_MINT_RECONCILED"],
            "Contributii_BNR": contrib_df,
            "Grouped_SHAP": shap_df,
            "BVAR_IRF": irf_df,
            "ACI_Calibrare": aci_summary_df,
        },
    )
    elapsed_s = time.perf_counter() - t0
    md_path = write_executive_markdown_report(
        reports_dir / f"Raport_Executiv_Inflatie_Romania_{scenario}.md",
        as_of=as_of_str,
        scenario=scenario,
        fan_df=fan_df,
        contrib_df=contrib_df,
        shap_df=shap_df,
        irf_df=irf_df,
        aci_summary_df=aci_summary_df,
        chart_paths=chart_paths,
        elapsed_s=elapsed_s,
    )
    print(
        f"Run lunar finalizat in {elapsed_s:.1f}s | MinT err={max(post_errs):.2e} pp | "
        f"Excel={excel_path} | Raport={md_path}."
    )
    return 0


def cmd_compare_scenarios(
    config_dir: Path,
    data_dir: Path,
    reports_dir: Path,
    as_of: str | None = None,
    scenarios: tuple[str, ...] | list[str] = ("baseline", "adverse_energy", "disinflation_fast"),
    horizon: int = 24,
) -> int:
    """Compara traiectoriile reconciliate 24M pe mai multe scenarii macroeconomice si exporta raport/grafic."""
    cfg = load_and_validate_configs(config_dir)
    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    weights_hist = _read_processed(data_dir / "processed" / "master_weights_monthly")
    if panel.empty:
        raise FileNotFoundError("master_panel_monthly nu exista; rulati intai `build-master-panel`.")

    if as_of:
        as_of_ts = pd.Timestamp(as_of)
        max_p = as_of_ts.to_period("M")
        masked_panel = RaggedEdgeAligner(cfg.publication_lags).mask_future_releases(panel.loc[:max_p], as_of_ts)
        as_of_str = str(as_of_ts.date())
    else:
        masked_panel = panel.copy()
        as_of_str = str(masked_panel["IPC_TOTAL_INDEX"].dropna().index[-1])

    mint_targets = (
        "IPC_TOTAL_INDEX",
        "CORE2_AJUSTAT_INDEX",
        "CORE_SERV_INDEX",
        "EXOG_FUELS_INDEX",
        "EXOG_ENERGY_INDEX",
    )
    comp_parts = []
    exog_summary_rows = []
    max_mint_err = 0.0
    bnr_t, bnr_tol = 2.5, 1.0

    for sc in scenarios:
        sc_path = config_dir / "scenarios" / f"{sc}.yaml"
        if not sc_path.exists():
            raise FileNotFoundError(f"Scenariul `{sc}` nu exista in {sc_path}.")
        sc_cfg = load_yaml(sc_path)
        if sc == "baseline":
            bnr_t = float(sc_cfg.get("target_band", {}).get("bnr_target_pct", 2.5))
            bnr_tol = float(sc_cfg.get("target_band", {}).get("tolerance_pp", 1.0))

        live_df, fwd, _last_p, post_errs = _generate_live_reconciled_df(
            cfg, masked_panel, weights_hist, sc_cfg, data_dir, horizon=horizon
        )
        max_mint_err = max(max_mint_err, float(max(post_errs)) if post_errs else 0.0)

        sub_mint = live_df[
            (live_df["model"] == "ENS_MINT_RECONCILED") & (live_df["target"].isin(mint_targets))
        ].copy()
        sub_hicp = live_df[
            (live_df["model"] == "ENS_HORIZON_BLEND") & (live_df["target"] == "RO_HICP_INDEX")
        ].copy()
        sub_all = pd.concat([sub_mint, sub_hicp], ignore_index=True)
        sub_all.insert(0, "scenario", sc)
        comp_parts.append(sub_all)

        row_ex = {"scenario": sc}
        for col in ("BRENT", "TTF", "EEX_BASE_M1", "EURRON", "CFA_INFLATION_12M"):
            if col in fwd.columns:
                row_ex[f"{col}_y1"] = float(fwd[col].iloc[:12].mean())
                row_ex[f"{col}_y2"] = float(fwd[col].iloc[12:].mean()) if len(fwd) > 12 else row_ex[f"{col}_y1"]
        exog_summary_rows.append(row_ex)

    comp_df = pd.concat(comp_parts, ignore_index=True) if comp_parts else pd.DataFrame()
    reports_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = reports_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    csv_path = reports_dir / "phase6_scenario_comparison_24m.csv"
    comp_df.to_csv(csv_path, index=False)

    chart_path = plot_scenario_comparison(
        masked_panel,
        comp_df,
        charts_dir / "scenario_comparison_ipc_core2.png",
        bnr_target=bnr_t,
        tolerance=bnr_tol,
    )

    key_dates = select_key_forecast_dates(comp_df["period"].astype(str).tolist())
    md_lines = [
        f"# Raport Comparativ Scenarii Macroeconomice (as-of `{as_of_str}`)",
        "",
        f"- **Scenarii evaluate**: {', '.join(f'`{s}`' for s in scenarios)}",
        f"- **Eroare maxima de coerenta MinT-Shrink**: `{max_mint_err:.2e} pp`",
        f"- **Grafic comparativ**: `{chart_path}`",
        "",
        "## 1. Traiectorii Anuale YoY (%) & Diferential fata de Baseline (pp)",
        "",
    ]

    scen_list = list(scenarios)
    for tgt, t_lbl in [
        ("IPC_TOTAL_INDEX", "IPC Total YoY (%)"),
        ("CORE2_AJUSTAT_INDEX", "CORE2 Ajustat YoY (%)"),
        ("CORE_SERV_INDEX", "Servicii de piata CORE_SERV YoY (%)"),
        ("RO_HICP_INDEX", "IAPC Armonizat YoY (%)"),
    ]:
        sub_t = comp_df[(comp_df["target"] == tgt) & (comp_df["period"].isin(key_dates))]
        if sub_t.empty:
            continue
        piv = sub_t.pivot(index="period", columns="scenario", values="yoy")
        md_lines.extend(
            [
                f"### {t_lbl}",
                "",
                "| Perioada | " + " | ".join(f"`{s}`" for s in scen_list if s in piv.columns) + " |",
                "|---:|" + "|".join(["---:"] * len([s for s in scen_list if s in piv.columns])) + "|",
            ]
        )
        for p_str in key_dates:
            if p_str not in piv.index:
                continue
            base_v = float(piv.loc[p_str, "baseline"]) if "baseline" in piv.columns else np.nan
            cells = []
            for sc in scen_list:
                if sc not in piv.columns:
                    continue
                val = float(piv.loc[p_str, sc])
                if sc == "baseline" or not np.isfinite(base_v):
                    cells.append(f"**{val:.2f}%**")
                else:
                    cells.append(f"{val:.2f}% ({val - base_v:+.2f} pp)")
            md_lines.append(f"| {p_str} | " + " | ".join(cells) + " |")
        md_lines.append("")

    if exog_summary_rows:
        md_lines.extend(
            [
                "## 2. Ipoteze Medii Forward pe Scenarii (An 1 / An 2)",
                "",
                "| Scenariu | Brent ($/bbl) | TTF (EUR/MWh) | EEX (EUR/MWh) | EUR/RON | CFA 12M (%) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in exog_summary_rows:
            md_lines.append(
                f"| `{r['scenario']}` | "
                f"{r.get('BRENT_y1', np.nan):.1f} / {r.get('BRENT_y2', np.nan):.1f} | "
                f"{r.get('TTF_y1', np.nan):.1f} / {r.get('TTF_y2', np.nan):.1f} | "
                f"{r.get('EEX_BASE_M1_y1', np.nan):.1f} / {r.get('EEX_BASE_M1_y2', np.nan):.1f} | "
                f"{r.get('EURRON_y1', np.nan):.3f} / {r.get('EURRON_y2', np.nan):.3f} | "
                f"{r.get('CFA_INFLATION_12M_y1', np.nan):.2f} / {r.get('CFA_INFLATION_12M_y2', np.nan):.2f} |"
            )

    md_path = reports_dir / "Raport_Comparativ_Scenarii.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(
        f"Comparatie scenarii salvata: {csv_path} ({len(comp_df)} randuri), grafic={chart_path}, raport={md_path}"
    )
    return 0


def cmd_check_data_gaps(data_dir: Path) -> int:
    manual_core = load_manual_core_series(data_dir / "manual")
    sub_exists = (data_dir / "manual" / "subcomponente_ipc_calculate.csv").exists()
    print("=== Audit Acoperire Date (Proprietare & Publice) ===")
    status_p1 = "PREZENTE" if (not manual_core.empty or sub_exists) else "LIPSA — necesar export BNR"
    print(f"[P1] Serii BNR CORE2 ajustat & sub-componente (data/manual/): {status_p1}")
    for label, fname in [
        ("Date lunare OneDrive", "local_macro_monthly"),
        ("Date zilnice HF->lunare", "local_daily_hf_monthly"),
        ("PIB trimestrial", "local_quarterly_gdp"),
        ("Eurostat HICP prc_hicp_minr", "eurostat_hicp_i25"),
        ("Sondaje DG ECFIN", "eurostat_dg_ecfin_surveys"),
        ("Master Panel unificat", "master_panel_monthly"),
    ]:
        exists = any((data_dir / "processed" / f"{fname}{ext}").exists() for ext in (".parquet", ".csv"))
        print(f"  - {label}: {'OK' if exists else 'NEINGESTAT'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inflation-ro", description="Pipeline forecast inflatie Romania")
    parser.add_argument("--config-dir", type=Path, default=GEMINI_ROOT / "config")
    parser.add_argument("--data-dir", type=Path, default=GEMINI_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=GEMINI_ROOT / "reports")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-config", help="Valideaza fisierele YAML de configurare")
    sub.add_parser("ingest-local", help="Ingereaza datele macro din OneDrive")
    sub.add_parser("ingest-eurostat", help="Descarca IAPC si sondaje DG ECFIN din Eurostat")
    sub.add_parser("sync-gdrive-manual", help="Sincronizeaza CSV/JSON din Google Drive Date Inflatie")
    p_mp = sub.add_parser("build-master-panel", help="Construieste Master Panel-ul unificat")
    p_mp.add_argument("--offline", action="store_true", help="Foloseste doar cache local fara BCE/Eurostat")
    sub.add_parser("run-benchmarks", help="Ruleaza backtesting pseudo-real-time pe suita benchmark")
    sub.add_parser(
        "run-econometric-backtest", help="Ruleaza backtesting Faza 3 (econometrie + exogene + bottom-up)"
    )
    p_fl = sub.add_parser("forecast-live-phase3", help="Genereaza prognoza operationala 24M pe curbele forward")
    p_fl.add_argument("--horizon", type=int, default=24)
    sub.add_parser("run-ml-backtest", help="Ruleaza backtesting Faza 4 (ML constrans, MRF, cuantila)")
    p_fl4 = sub.add_parser("forecast-live-phase4", help="Genereaza prognoza operationala ML + cuantile 24M")
    p_fl4.add_argument("--horizon", type=int, default=24)
    sub.add_parser("run-phase5-ensemble", help="Ruleaza Faza 5 (Ensembling + MinT-Shrink + Teste Statistice)")
    p_fl5 = sub.add_parser("forecast-live-phase5", help="Genereaza prognoza operationala reconciliata MinT pe 24M")
    p_fl5.add_argument("--horizon", type=int, default=24)
    p_run = sub.add_parser(
        "run", help="Pipeline operational lunar complet (MinT + ACI Fan Charts + Explicabilitate)"
    )
    p_run.add_argument("--as-of", type=str, default=None, help="Data simularii real-time YYYY-MM-DD")
    p_run.add_argument("--scenario", type=str, default="baseline", help="Numele scenariului din config/scenarios/")
    p_run.add_argument("--horizon", type=int, default=24)
    p_run.add_argument("--recompute-backtest", action="store_true", help="Recalculeaza OOS Faza 5 inainte de ACI")
    p_cmp = sub.add_parser(
        "compare-scenarios", help="Compara prognozele 24M pe scenarii (baseline, adverse, disinflation)"
    )
    p_cmp.add_argument("--as-of", type=str, default=None, help="Data simularii real-time YYYY-MM-DD")
    p_cmp.add_argument(
        "--scenarios",
        nargs="+",
        default=["baseline", "adverse_energy", "disinflation_fast"],
        help="Lista scenariilor din config/scenarios/",
    )
    p_cmp.add_argument("--horizon", type=int, default=24)
    p_mr = sub.add_parser(
        "monthly-refresh", help="Actualizare lunara completa: ingestie, Faza 5, 3 scenarii, PDF & PPTX"
    )
    p_mr.add_argument("--as-of", type=str, default=None, help="Data referinta YYYY-MM-DD (implicit azi)")
    p_mr.add_argument("--skip-online", action="store_true", help="Sare sincronizarea online Drive/Eurostat/ECB")
    p_mr.add_argument(
        "--no-recompute-backtest", action="store_true", help="Nu recalculeaza backtest-ul OOS Faza 5"
    )
    p_mr.add_argument("--skip-docs", action="store_true", help="Nu regenereaza Research Paper PDF si PPTX")
    p_mr.add_argument("--horizon", type=int, default=24)
    sub.add_parser("check-data-gaps", help="Verifica seriile ingerate vs. date proprietare lipsa")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        return cmd_validate_config(args.config_dir)
    if args.command == "ingest-local":
        return cmd_ingest_local(args.config_dir, args.data_dir)
    if args.command == "ingest-eurostat":
        return cmd_ingest_eurostat(args.config_dir, args.data_dir)
    if args.command == "sync-gdrive-manual":
        return cmd_sync_gdrive_manual(args.config_dir, args.data_dir)
    if args.command == "build-master-panel":
        return cmd_build_master_panel(args.data_dir, offline=args.offline)
    if args.command == "run-benchmarks":
        return cmd_run_benchmarks(args.config_dir, args.data_dir, args.reports_dir)
    if args.command == "run-econometric-backtest":
        return cmd_run_econometric_backtest(args.config_dir, args.data_dir, args.reports_dir)
    if args.command == "forecast-live-phase3":
        return cmd_forecast_live_phase3(args.config_dir, args.data_dir, args.reports_dir, horizon=args.horizon)
    if args.command == "run-ml-backtest":
        return cmd_run_ml_backtest(args.config_dir, args.data_dir, args.reports_dir)
    if args.command == "forecast-live-phase4":
        return cmd_forecast_live_phase4(args.config_dir, args.data_dir, args.reports_dir, horizon=args.horizon)
    if args.command == "run-phase5-ensemble":
        return cmd_run_phase5_ensemble(args.config_dir, args.data_dir, args.reports_dir)
    if args.command == "forecast-live-phase5":
        return cmd_forecast_live_phase5(args.config_dir, args.data_dir, args.reports_dir, horizon=args.horizon)
    if args.command == "run":
        return cmd_run_monthly(
            args.config_dir,
            args.data_dir,
            args.reports_dir,
            as_of=args.as_of,
            scenario=args.scenario,
            horizon=args.horizon,
            recompute_backtest=args.recompute_backtest,
        )
    if args.command == "compare-scenarios":
        return cmd_compare_scenarios(
            args.config_dir,
            args.data_dir,
            args.reports_dir,
            as_of=args.as_of,
            scenarios=args.scenarios,
            horizon=args.horizon,
        )
    if args.command == "monthly-refresh":
        from inflation_ro.monthly_refresh import run_monthly_refresh

        return run_monthly_refresh(
            config_dir=args.config_dir,
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            as_of=args.as_of,
            skip_online=args.skip_online,
            recompute_backtest=not args.no_recompute_backtest,
            skip_docs=args.skip_docs,
            horizon=args.horizon,
        )
    if args.command == "check-data-gaps":
        return cmd_check_data_gaps(args.data_dir)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
