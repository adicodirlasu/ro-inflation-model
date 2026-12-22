"""Teste pentru algebra MoM->YoY/A12, ajustarea fiscala, price-updating si RaggedEdgeAligner."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_ro.config_schemas import load_and_validate_configs
from inflation_ro.preprocessing.ragged_edge import RaggedEdgeAligner
from inflation_ro.preprocessing.target_transforms import (
    index_to_a12,
    index_to_mom_log,
    index_to_yoy,
    mom_log_to_index,
    price_update_weights,
    reconstruct_forecast_paths,
)
from inflation_ro.preprocessing.tax_adjust import (
    build_headline_tax_wedge_series,
    build_tax_wedge_series,
    remove_first_round_tax_effects,
)

GEMINI_ROOT = Path(__file__).resolve().parents[1]


class TestTransformsAndRaggedEdge(unittest.TestCase):
    def test_roundtrip_index_mom_yoy_a12(self) -> None:
        idx = pd.period_range("2022-01", "2026-12", freq="M")
        # Simulam crestere lunara de ~0.5% cu un soc discret in 2025-07 (+2.5 pp)
        rng = np.random.default_rng(42)
        mom_true = pd.Series(0.45 + rng.normal(0, 0.15, len(idx)), index=idx)
        mom_true.loc[pd.Period("2025-07", "M")] += 2.50

        levels = mom_log_to_index(mom_true, base_value=100.0, base_period=idx[0])
        mom_back = index_to_mom_log(levels).dropna()
        np.testing.assert_allclose(mom_back.values, mom_true.iloc[1:].values, atol=1e-10)

        # Reconstructia din ultimul punct istoric 2024-12 pe 24 luni (2025-01..2026-12)
        hist = levels.loc[: pd.Period("2024-12", "M")]
        fut_const = mom_true.loc[pd.Period("2025-01", "M") :].copy()
        wedge = pd.Series(0.0, index=fut_const.index)
        wedge.loc[pd.Period("2025-07", "M")] = 2.50
        fut_const.loc[pd.Period("2025-07", "M")] -= 2.50

        rec = reconstruct_forecast_paths(hist, fut_const, wedge)
        yoy_exact = index_to_yoy(levels).reindex(rec.index)
        a12_exact = index_to_a12(levels).reindex(rec.index)

        np.testing.assert_allclose(rec["index_level"].values, levels.reindex(rec.index).values, atol=1e-10)
        np.testing.assert_allclose(rec["yoy"].values, yoy_exact.values, atol=1e-10)
        np.testing.assert_allclose(rec["a12"].values, a12_exact.values, atol=1e-10)

        # Efectul de baza la 12 luni dupa soc (2026-07) scade brusc YoY fata de 2026-06
        self.assertLess(rec.loc[pd.Period("2026-07", "M"), "yoy"], rec.loc[pd.Period("2026-06", "M"), "yoy"] - 1.5)

    def test_tax_wedge_removal(self) -> None:
        cfg = load_and_validate_configs(GEMINI_ROOT / "config")
        idx = pd.period_range("2025-01", "2026-06", freq="M")
        energy_wedge = build_tax_wedge_series(idx, cfg.fiscal_calendar, "EXOG_ENERGY")
        self.assertAlmostEqual(energy_wedge.loc[pd.Period("2025-07", "M")], 18.50)

        headline_wedge = build_headline_tax_wedge_series(
            idx, cfg.fiscal_calendar, cfg.hierarchy.annual_ipc_weights
        )
        self.assertGreater(headline_wedge.loc[pd.Period("2025-07", "M")], 1.0)
        self.assertGreater(headline_wedge.loc[pd.Period("2025-08", "M")], 1.0)

        raw_mom = pd.Series(2.0, index=idx)
        clean = remove_first_round_tax_effects(raw_mom, energy_wedge)
        self.assertAlmostEqual(clean.loc[pd.Period("2025-07", "M")], 2.0 - 18.50)

    def test_price_update_weights(self) -> None:
        base_w = {"A": 50.0, "B": 50.0}
        dec_prev = {"A": 100.0, "B": 100.0}
        dec_curr = {"A": 120.0, "B": 100.0}
        upd = price_update_weights(base_w, dec_prev, dec_curr)
        self.assertAlmostEqual(sum(upd.values()), 100.0)
        self.assertGreater(upd["A"], upd["B"])

    def test_ragged_edge_anti_leakage(self) -> None:
        cfg = load_and_validate_configs(GEMINI_ROOT / "config")
        aligner = RaggedEdgeAligner(cfg.publication_lags)
        idx = pd.period_range("2026-06", "2026-09", freq="M")
        df1 = pd.DataFrame(
            {
                "EURRON": [5.0, 5.1, 5.2, 5.3],
                "RO_CPI_INDEX": [110.0, 111.0, 112.0, 113.0],
                "RO_NET_WAGE": [5000.0, 5100.0, 5200.0, 5300.0],
            },
            index=idx,
        )
        # Perturbam observatiile viitoare (2026-09) in df2
        df2 = df1.copy()
        df2.loc[pd.Period("2026-09", "M"), :] = 9999.0

        # La data 2026-09-15:
        # - EURRON (lag 0) disponibil pana la 2026-08 (2026-09 end=2026-09-30 > 2026-09-15)
        # - RO_CPI_INDEX (lag 12) pentru 2026-08 se publica pe 2026-09-12 <= 2026-09-15 -> disponibil!
        # - RO_NET_WAGE (lag 43) pentru 2026-08 se publica pe 2026-10-13 > 2026-09-15 -> NaN!
        m1 = aligner.mask_future_releases(df1, "2026-09-15")
        m2 = aligner.mask_future_releases(df2, "2026-09-15")

        pd.testing.assert_frame_equal(m1, m2)
        self.assertTrue(np.isnan(m1.loc[pd.Period("2026-09", "M"), "EURRON"]))
        self.assertAlmostEqual(m1.loc[pd.Period("2026-08", "M"), "RO_CPI_INDEX"], 112.0)
        self.assertTrue(np.isnan(m1.loc[pd.Period("2026-08", "M"), "RO_NET_WAGE"]))
        self.assertAlmostEqual(m1.loc[pd.Period("2026-07", "M"), "RO_NET_WAGE"], 5100.0)


if __name__ == "__main__":
    unittest.main()
