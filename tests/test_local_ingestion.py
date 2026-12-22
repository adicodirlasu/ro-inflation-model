"""Teste pentru ingestia datelor lunare si zilnice."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from inflation_ro.ingestion.bnr_ins_client import parse_bnr_fx_xml
from inflation_ro.ingestion.eurostat_client import parse_jsonstat
from inflation_ro.ingestion.local_macro import load_onedrive_daily, load_onedrive_monthly


class TestIngestion(unittest.TestCase):
    def test_load_onedrive_monthly_and_daily_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_m = Path(tmp) / "monthly.csv"
            p_m.write_text("Luna,RO_CPI_INDEX,EURRON\n2025-01,100.0,4.97\n2025-02,100.5,4.98\n", encoding="utf-8")
            df_m = load_onedrive_monthly(p_m)
            self.assertEqual(df_m.shape, (2, 2))
            self.assertEqual(str(df_m.index[0]), "2025-01")

            p_d = Path(tmp) / "daily.csv"
            p_d.write_text(
                "Data,EURRON_D,ROBOR_3M,RO_YIELD_RON_1Y,RO_YIELD_RON_10Y\n"
                "2025-01-03,4.970,5.90,6.10,7.20\n"
                "2025-01-06,4.975,5.92,6.15,7.25\n",
                encoding="utf-8",
            )
            df_d, df_hf = load_onedrive_daily(p_d)
            self.assertEqual(len(df_d), 2)
            self.assertAlmostEqual(df_hf.loc[pd.Period("2025-01", "M"), "EURRON_D_EOP"], 4.975)
            self.assertAlmostEqual(df_hf.loc[pd.Period("2025-01", "M"), "RO_YIELD_SLOPE_10Y_1Y"], 1.10)

    def test_parse_bnr_fx_xml(self) -> None:
        xml_sample = b"""<?xml version="1.0" encoding="utf-8"?>
        <DataSet xmlns="http://www.bnr.ro/xsd">
          <Body>
            <Cube date="2026-11-17">
              <Rate currency="EUR">5.3485</Rate>
              <Rate currency="USD">4.8500</Rate>
              <Rate currency="HUF" multiplier="100">1.3000</Rate>
            </Cube>
          </Body>
        </DataSet>"""
        df = parse_bnr_fx_xml(xml_sample, currencies=("EUR", "USD"))
        self.assertAlmostEqual(df.iloc[0]["EURRON"], 5.3485)
        self.assertAlmostEqual(df.iloc[0]["USDRON"], 4.8500)

    def test_parse_jsonstat(self) -> None:
        sample = {
            "id": ["geo", "coicop18", "time"],
            "size": [1, 2, 2],
            "dimension": {
                "geo": {"category": {"index": {"RO": 0}}},
                "coicop18": {"category": {"index": {"CP00": 0, "SERV": 1}}},
                "time": {"category": {"index": {"2026-01": 0, "2026-02": 1}}},
            },
            "value": {"0": 100.0, "1": 100.5, "2": 101.0, "3": 101.8},
        }
        df = parse_jsonstat(sample)
        self.assertEqual(len(df), 4)
        self.assertSetEqual(set(df["coicop18"]), {"CP00", "SERV"})


if __name__ == "__main__":
    unittest.main()
