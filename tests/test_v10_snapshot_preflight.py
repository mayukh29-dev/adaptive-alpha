"""Operational preflight gates, using synthetic data and stubbed dependencies."""
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

from research.v10_snapshot_preflight import (
    market_close_ready, ledger_check, inspect_provenance, evaluate
)


class PreflightTests(unittest.TestCase):
    def test_new_york_close_gate(self):
        signal=pd.Timestamp("2026-12-31")
        early=datetime(2026,12,31,21,30,tzinfo=timezone.utc)  # 16:30 EST
        late=datetime(2027,1,1,0,30,tzinfo=timezone.utc)      # 19:30 EST, Dec 31
        self.assertFalse(market_close_ready(signal,early)[0])
        self.assertTrue(market_close_ready(signal,late)[0])

    def test_duplicate_snapshot_block(self):
        with tempfile.TemporaryDirectory() as folder:
            from research.v10_forward import write_once
            write_once(Path(folder)/"snapshots"/"2026-12-31.json",
                       {"signal_date":"2026-12-31"})
            ok,detail=ledger_check(folder,"2026-12-31")
            self.assertFalse(ok)
            self.assertIn("already exists",detail)
            ok,detail=ledger_check(folder,"2027-01-29")
            self.assertTrue(ok)

    def test_missing_manifest_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            ok,detail=inspect_provenance(folder,"ignored",{},None,
                                         pd.Timestamp("2026-12-31"))
            self.assertFalse(ok)
            self.assertIn("manifest",detail)

    def test_midmonth_blocks_without_training(self):
        days=pd.bdate_range("2025-01-01",periods=300)
        dates=pd.DatetimeIndex(days)
        sectors={f"T{i}":f"S{i//10}" for i in range(107)}
        # Force 11 sectors: last sector has seven names.
        prices=pd.DataFrame({k:np.full(len(days),100.0)
                             for k in sectors},index=dates)
        prices["SPY"]=100.
        now=datetime(2026,3,1,tzinfo=timezone.utc)
        with patch.dict(sys.modules,{"v10_forward":__import__("research.v10_forward",fromlist=["*"]),
                                     "v10_walkforward":SimpleNamespace()}):
            with patch("research.v10_snapshot_preflight.inspect_provenance",
                       return_value=(True,"provisional verified")):
                report=evaluate(prices,sectors,now,"history","master","ledger",
                                feature_check=False)
        self.assertEqual(report["status"],"BLOCKED")
        self.assertTrue(any(not x["ok"] for x in report["checks"]))


if __name__=="__main__":
    unittest.main()
