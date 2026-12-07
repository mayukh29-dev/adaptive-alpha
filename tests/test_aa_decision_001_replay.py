"""AA-DECISION-001 tests: as-of decisions, maturity, and missing outcomes."""
import unittest
import numpy as np
import pandas as pd
from research.aa_decision_001_replay import replay

def prices():
    days=pd.bdate_range("2020-01-01","2022-04-30")
    x=np.arange(len(days),dtype=float)
    return pd.DataFrame({
        "SPY":100+0.08*x,
        "UP":50+0.18*x,
        "DOWN":180-0.12*x,
        "FLAT":70+0.005*x,
    },index=days)

class DecisionReplayTests(unittest.TestCase):
    def test_replay_counts_and_policy(self):
        out=replay(prices(),split="validation",cost_bps=25)
        self.assertGreater(out["signal_months"],0)
        self.assertFalse(out["decision_authorized"])
        self.assertEqual(out["policy_version"],"decision-research-0.1")
        self.assertEqual(sum(out["classification_counts"].values()),out["stock_months_total"])
        self.assertEqual(out["signal_horizon_sessions"],21)
        self.assertTrue(0<out["rated_coverage_fraction"]<=1)

    def test_future_data_does_not_change_earlier_periods(self):
        first=prices().loc[:"2021-08-31"].copy()
        baseline=replay(first,split="validation")
        extended=prices()
        extended.loc["2021-11-01":,"UP"]*=3
        changed=replay(extended.loc[:"2021-08-31"],split="validation")
        self.assertEqual(baseline["classification_counts"],changed["classification_counts"])
        self.assertEqual(baseline["group_metrics"],changed["group_metrics"])

    def test_missing_future_price_fails_closed(self):
        p=prices()
        at=p.index.get_loc(pd.Timestamp("2021-04-30"))
        p.loc[p.index[at+21],"UP"]=np.nan
        with self.assertRaisesRegex(ValueError,"missing later price"):
            replay(p,split="validation")

    def test_bad_calendar_and_cost_rejected(self):
        p=prices()
        with self.assertRaisesRegex(ValueError,"calendar"):
            replay(p.iloc[::-1],split="validation")
        with self.assertRaisesRegex(ValueError,"Costs"):
            replay(p,split="validation",cost_bps=-1)

    def test_incomplete_last_month_excluded(self):
        p=prices().loc[:"2021-03-05"]
        out=replay(p,split="validation")
        self.assertEqual(out["signal_months"],1)
        self.assertEqual(out["monthly"][-1]["signal_date"],"2021-01-29")

if __name__=="__main__":
    unittest.main()
