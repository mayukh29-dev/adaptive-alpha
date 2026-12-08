"""Tests for read-only AA-PREDICT-003 diagnosis and fail-closed provenance."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.aa_predict_003_diagnostics import (
    ARMS, block_band, read_report, run, spy_regimes, stability
)

def write_fixture(path,split,shift=0):
    dates=pd.date_range("2021-01-31" if split=="validation" else "2023-01-31",
                        periods=8,freq="ME")
    monthly={}
    for name in ARMS:
        rows=[]
        for i,d in enumerate(dates):
            rows.append({
                "signal_date":d.strftime("%Y-%m-%d"),
                "maturity_date":(d+pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                "train_last_maturity_date":(d-pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                "stocks":20,
                "rank_ic":float((i-3)/20+shift/100),
                "top_bottom_spread_pp":float(i-2+shift),
                "classification_counts":{"BUY CANDIDATE":4,"HOLD / WATCH":12,"AVOID CANDIDATE":4},
                "BUY CANDIDATE":{"n":4,"mean_excess_pp":float(2+i/5)},
                "AVOID CANDIDATE":{"n":4,"mean_excess_pp":float(-1-i/8)},
            })
        monthly[name]=rows
    doc={"experiment_id":"AA-PREDICT-002",
         "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
         "decision_authorized":False,"split":split,"monthly":monthly}
    path.write_text(json.dumps(doc))

class DiagnosticTests(unittest.TestCase):
    def test_concentration_and_reproducibility(self):
        v=stability([{"signal_date":f"2023-{i:02d}-28","spread":float(i)}
                     for i in range(1,13)],"spread")
        self.assertEqual(v["n"],12)
        self.assertEqual(v["excluded_count"],1)
        self.assertEqual(block_band([1,2,3,4,5,6]),block_band([1,2,3,4,5,6]))

    def test_full_reports_align_and_diagnose(self):
        with tempfile.TemporaryDirectory() as td:
            va=Path(td)/"validation.json";te=Path(td)/"test.json"
            write_fixture(va,"validation")
            write_fixture(te,"test",1)
            result=run(va,te)
            self.assertEqual(result["status"],"EXPLORATORY_DIAGNOSTICS_ONLY")
            self.assertFalse(result["decision_authorized"])
            self.assertEqual(result["results"]["test"]["arms"]["v2_hybrid_rank"]["buy_avoid_monthly_spread"]["matched_months"],8)
            self.assertEqual(result["results"]["validation"]["arms"]["v2_hybrid_rank"]["rank_ic"]["n"],8)

    def test_reject_incomplete_console_summary(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"brief.json"
            p.write_text(json.dumps({"experiment_id":"AA-PREDICT-002",
                "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
                "decision_authorized":False,"summary":{}}))
            with self.assertRaisesRegex(ValueError,"FULL JSON"):
                read_report(p)

    def test_reject_future_training(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bad.json"
            write_fixture(p,"validation")
            data=json.loads(p.read_text())
            data["monthly"]["v2_hybrid_rank"][0]["train_last_maturity_date"]="2030-01-01"
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"future"):
                read_report(p)

    def test_regime_uses_only_past_prices(self):
        dates=pd.bdate_range("2022-01-03",periods=90)
        p=pd.DataFrame({"SPY":np.linspace(100,120,len(dates))},index=dates)
        day=dates[75].strftime("%Y-%m-%d")
        first=spy_regimes(p,[day])
        changed=p.copy()
        changed.loc[dates[80]:,"SPY"]*=0.3
        self.assertEqual(first,spy_regimes(changed,[day]))
        self.assertEqual(first[day],"UPTREND")

if __name__=="__main__":
    unittest.main()
