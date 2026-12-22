"""Teste pentru modelele benchmark si backtester-ul pseudo-real-time."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inflation_ro.config_schemas import load_and_validate_configs
from inflation_ro.evaluation.backtest import PseudoRealTimeBacktester
from inflation_ro.evaluation.metrics import directional_accuracy, gaussian_crps, rmse
from inflation_ro.models.benchmarks import (
    ARForecaster,
    AtkesonOhanianForecaster,
    SARIMAXForecaster,
    UCSVForecaster,
)
from inflation_ro.preprocessing.target_transforms import mom_log_to_index

GEMINI_ROOT = Path(__file__).resolve().parents[1]


class TestBenchmarksAndBacktest(unittest.TestCase):
    def test_benchmark_models_fit_predict(self) -> None:
        idx = pd.period_range("2012-01", periods=100, freq="M")
        rng = np.random.default_rng(7)
        seas = 0.25 * np.sin(2.0 * np.pi * np.arange(len(idx)) / 12.0)
        y = pd.Series(0.35 + seas + rng.normal(0, 0.12, len(idx)), index=idx)

        for model in [
            AtkesonOhanianForecaster(12),
            ARForecaster(6),
            SARIMAXForecaster(maxiter=25),
            UCSVForecaster(),
        ]:
            fc = model.fit_predict(y, horizon=24)
            self.assertEqual(len(fc.point), 24)
            self.assertFalse(fc.point.isna().any(), msg=f"NaN in {model.name}")
            self.assertIsNotNone(fc.std)
            self.assertTrue((fc.std > 0).all())

        crps = gaussian_crps(np.array([2.5, 3.0]), np.array([2.4, 3.2]), np.array([0.5, 0.6]))
        self.assertGreaterEqual(crps, 0.0)
        self.assertAlmostEqual(rmse(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0.0)
        self.assertAlmostEqual(
            directional_accuracy(np.array([3.0, 1.0]), np.array([2.5, 1.5]), np.array([2.0, 2.0])), 1.0
        )

    def test_pseudo_real_time_backtester_synthetic(self) -> None:
        cfg = load_and_validate_configs(GEMINI_ROOT / "config")
        idx = pd.period_range("2010-01", "2023-12", freq="M")
        rng = np.random.default_rng(99)
        mom = pd.Series(0.3 + rng.normal(0, 0.15, len(idx)), index=idx)
        levels = mom_log_to_index(mom, base_value=100.0, base_period=idx[0]).iloc[1:]
        levels = pd.concat([pd.Series([100.0], index=pd.PeriodIndex([idx[0]], freq="M")), levels])

        panel = pd.DataFrame({"IPC_TOTAL_INDEX": levels}, index=idx)
        bt = PseudoRealTimeBacktester(
            panel=panel,
            configs=cfg,
            horizons=(1, 6, 12),
            eval_start="2018-01",
            eval_end="2022-06",
        )
        res = bt.run(
            target_cols=["IPC_TOTAL_INDEX"],
            models=[AtkesonOhanianForecaster(12), UCSVForecaster()],
        )
        self.assertFalse(res.predictions.empty)
        self.assertFalse(res.summary.empty)
        self.assertFalse(res.by_regime.empty)
        self.assertSetEqual(set(res.summary["horizon"]), {1, 6, 12})


if __name__ == "__main__":
    unittest.main()
