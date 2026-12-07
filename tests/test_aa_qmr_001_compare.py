"""Tests for AA-QMR-001 aligned baseline experiment and fail-closed challengers."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research.aa_qmr_001_compare import run, ensure_aligned, load_arm


def sample():
    return pd.DataFrame([
        {"signal_date":"2023-01-31","next_date":"2023-02-28","split":"test",
         "strategy_return":0.03,"turnover":0.5,"spy_return":0.015},
        {"signal_date":"2023-02-28","next_date":"2023-03-31","split":"test",
         "strategy_return":-0.01,"turnover":0.3,"spy_return":-0.02},
    ])


class ExperimentTests(unittest.TestCase):
    def test_all_three_baselines_same_window(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            (path/"evaluation.json").write_text(json.dumps({"cost_bps":10.0}))
            for name in ("momentum","recovery","hybrid"):
                sample().to_csv(path/f"{name}_monthly.csv",index=False)
            result=run(path)
            self.assertEqual(len(result["baseline_metrics"]),3)
            self.assertEqual(len(result["challengers"]),3)
            self.assertEqual(result["evidence_class"],"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED")
            self.assertFalse(result["live_authorization"])
            self.assertEqual(result["comparison_cost_bps"],25.0)
            self.assertEqual(result["baseline_metrics"]["original_recovery_v10"]["months"],2)

    def test_missing_source_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                run(Path(td))

    def test_challenger_ingestion_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/"evaluation.json").write_text('{"cost_bps":10}')
            with self.assertRaisesRegex(ValueError,"provenance"):
                run(Path(td),allow_challengers=True)

    def test_repricing_exact(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"x.csv"
            sample().to_csv(p,index=False)
            d=load_arm(p,10,25,"test")
            self.assertAlmostEqual(d.net_comparable.iloc[0],0.03-0.5*15/10000)

    def test_misalignment_refused(self):
        a=sample()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            a.to_csv(path/"a.csv",index=False)
            a.iloc[1:].to_csv(path/"b.csv",index=False)
            x=load_arm(path/"a.csv",10,25,"test")
            y=load_arm(path/"b.csv",10,25,"test")
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                ensure_aligned({"a":x,"b":y})

    def test_spy_mismatch_refused(self):
        d=sample()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            d.to_csv(path/"a.csv",index=False)
            changed=d.copy()
            changed.loc[0,"spy_return"]=0.02
            changed.to_csv(path/"b.csv",index=False)
            a=load_arm(path/"a.csv",10,25,"test")
            b=load_arm(path/"b.csv",10,25,"test")
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                ensure_aligned({"a":a,"b":b})

if __name__=="__main__":
    unittest.main()
