"""Teste unitare pentru InflationFeaturePipeline si verificarea zero-leakage bit-cu-bit."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from inflation_ro.features.pipeline import (
    InflationFeaturePipeline,
    one_sided_hp_cycle,
    orthodox_easter_date,
    orthodox_easter_month_indicator,
)


class TestFeaturePipeline(unittest.TestCase):
    def test_orthodox_easter_dates(self) -> None:
        self.assertEqual(orthodox_easter_date(2024).month, 5)  # 5 mai 2024
        self.assertEqual(orthodox_easter_date(2025).month, 4)  # 20 aprilie 2025
        self.assertEqual(orthodox_easter_date(2026).month, 4)  # 12 aprilie 2026

        idx = pd.period_range("2025-01", "2025-12", freq="M")
        ind = orthodox_easter_month_indicator(idx)
        self.assertEqual(ind.loc[pd.Period("2025-04", "M")], 1.0)
        self.assertEqual(ind.sum(), 1.0)

    def test_zero_leakage_bitwise_in_window(self) -> None:
        idx = pd.period_range("2015-01", periods=120, freq="M")
        rng = np.random.default_rng(123)
        df1 = pd.DataFrame(
            {
                "EURRON": 4.5 + np.cumsum(rng.normal(0.002, 0.01, len(idx))),
                "USDRON": 4.1 + np.cumsum(rng.normal(0.002, 0.02, len(idx))),
                "RO_NET_WAGE": 2500.0 * np.exp(np.cumsum(rng.normal(0.006, 0.005, len(idx)))),
                "RO_PPI": 100.0 * np.exp(np.cumsum(rng.normal(0.004, 0.008, len(idx)))),
                "RO_IPI_INDEX": 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.01, len(idx)))),
                "RO_RETAIL_INDEX": 100.0 * np.exp(np.cumsum(rng.normal(0.004, 0.01, len(idx)))),
                "RO_SERVICES_POP_INDEX": 100.0 * np.exp(np.cumsum(rng.normal(0.003, 0.01, len(idx)))),
                "RO_CONSTRUCTION_INDEX": 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.02, len(idx)))),
                "RO_UNEMPLOYMENT_SA": 5.5 + rng.normal(0, 0.3, len(idx)),
                "RO_POLICY": np.full(len(idx), 4.0),
                "ROBOR_3M": 4.5 + rng.normal(0, 0.2, len(idx)),
                "RO_CPI_YOY": 3.5 + rng.normal(0, 1.5, len(idx)),
                "EI_TEST": rng.normal(0, 5.0, len(idx)),
            },
            index=idx,
        )
        y_mom1 = pd.Series(0.35 + rng.normal(0, 0.2, len(idx)), index=idx)

        # Perturbam agresiv toate observatiile de dupa t=80 in df2
        df2 = df1.copy()
        df2.iloc[80:] = df2.iloc[80:] * 100.0
        y_mom2 = y_mom1.copy()
        y_mom2.iloc[80:] = 50.0

        pipe1 = InflationFeaturePipeline().fit(df1.iloc[:80], y_mom1.iloc[:80])
        feats1 = pipe1.transform(df1.iloc[:80], y_mom1.iloc[:80])

        pipe2 = InflationFeaturePipeline().fit(df2.iloc[:80], y_mom2.iloc[:80])
        feats2 = pipe2.transform(df2.iloc[:80], y_mom2.iloc[:80])

        pd.testing.assert_frame_equal(feats1, feats2)

        # Filtru HP unilateral pe [0..80] este identic cu cel pe seria perturbata [0..80]
        gap1 = one_sided_hp_cycle(df1["RO_IPI_INDEX"]).iloc[:80]
        gap2 = one_sided_hp_cycle(df2["RO_IPI_INDEX"]).iloc[:80]
        pd.testing.assert_series_equal(gap1, gap2)


if __name__ == "__main__":
    unittest.main()
