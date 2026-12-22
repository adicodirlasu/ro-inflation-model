"""Teste unitare pentru validarea configuratiilor YAML prin Pydantic."""

from __future__ import annotations

import unittest
from pathlib import Path

from inflation_ro.config_schemas import HierarchyWeightsConfig, load_and_validate_configs

GEMINI_ROOT = Path(__file__).resolve().parents[1]


class TestConfigs(unittest.TestCase):
    def test_all_project_configs_valid(self) -> None:
        cfg = load_and_validate_configs(GEMINI_ROOT / "config")
        self.assertEqual(len(cfg.hierarchy.bnr_components), 8)
        for yr, w_map in cfg.hierarchy.annual_ipc_weights.items():
            self.assertAlmostEqual(sum(w_map.values()), 100.0, places=3, msg=f"Suma invalida in {yr}")

    def test_invalid_weights_sum_raises(self) -> None:
        bad = {
            "bnr_components": [
                {
                    "code": "A",
                    "name": "A",
                    "group_bnr": "CORE2_AJUSTAT",
                    "group_ins": "FOOD",
                    "hicp_proxy": "FOOD_P",
                }
            ],
            "annual_ipc_weights": {"2026": {"A": 95.0}},
        }
        with self.assertRaises(ValueError):
            HierarchyWeightsConfig.model_validate(bad)


if __name__ == "__main__":
    unittest.main()
