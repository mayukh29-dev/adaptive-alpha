"""AA-PREDICT-005 integrity tests: provenance, parity, sector caps, leakage."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from research.aa_predict_005_robustness import (
    BUY, ARMS, SELECTED, weights, execute, agreement_audit,
    verify_report, run
)

def prices():
    ix=pd.bdate_range("2021-01-01","2021-08-31")
    t=np.arange(len(ix),dtype=float)
    return pd.DataFrame({"SPY":100+.1*t,"A":20+.08*t,"B":25-.02*t,
                         "C":30+.04*t,"D":40-.01*t},index=ix)

def records(p,split):
    dates=list(pd.Series(p.index,index=p.index).groupby(p.index.to_period("M")).last())[:7]
    items=[]
    for day in dates:
        idx=p.index.get_loc(day)
        entry=p.index[idx+1]
        for name in ARMS:
            for ticker,sector,classification in [
                ("A","Technology",BUY),("B","Technology",BUY),
                ("C","Energy",BUY),("D","Energy","AVOID CANDIDATE")]:
                if name=="v2_hybrid_direction":
                    classification=BUY if ticker=="A" else "HOLD / WATCH"
                if name=="ranking_direction_agreement":
                    classification=BUY if ticker=="A" else "HOLD / WATCH"
                items.append({"arm":name,"ticker":ticker,"sector":sector,
                              "signal_date":str(day.date()),"entry_date":str(entry.date()),
                              "maturity_date":str(p.index[idx+21].date()),
                              "train_last_maturity_date":"2020-10-01",
                              "candidate":classification})
    return items

def report(p,split):
    items=records(p,split)
    paths={a:execute(items,p,a,"equal_stock",25.) for a in ARMS}
    return {"experiment_id":"AA-PREDICT-004",
            "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
            "decision_authorized":False,"split":split,"model_predictions":items,
            "nonoverlapping_monthly_paper_buy_baskets":paths}

class RobustnessTests(unittest.TestCase):
    def test_sector_weights_cash_cap(self):
        rows=[{"ticker":s,"sector":"Technology","candidate":BUY} for s in ("A","B","C")]
        rows.append({"ticker":"D","sector":"Energy","candidate":BUY})
        eq=weights(rows,"equal_stock")
        es=weights(rows,"equal_sector")
        capped=weights(rows,"sector_cap_25pct")
        self.assertAlmostEqual(sum(eq.values()),1.)
        self.assertAlmostEqual(sum(es.values()),1.)
        self.assertAlmostEqual(sum(capped.values()),.5)
        self.assertAlmostEqual(sum(es[x] for x in ("A","B","C")),.5)

    def test_agreement_checks_identical_buys(self):
        p=prices()
        a=agreement_audit(records(p,"validation"))
        self.assertTrue(a["direction_buys_identical_to_agreement"])
        self.assertEqual(a["direction_buy_removed_by_ranking"],0)

    def test_missing_execution_price_fails(self):
        p=prices()
        items=records(p,"validation")
        date=items[0]["entry_date"]
        damaged=p.copy()
        damaged.at[pd.Timestamp(date),"A"]=np.nan
        with self.assertRaisesRegex(ValueError,"missing later executable"):
            execute(items,damaged,"v2_hybrid_rank","equal_stock",25.)

    def test_costs_lower_net_returns(self):
        p=prices()
        items=records(p,"validation")
        zero=execute(items,p,"v2_hybrid_rank","equal_stock",0.)
        costly=execute(items,p,"v2_hybrid_rank","equal_stock",100.)
        self.assertGreater(zero["cagr_pct"],costly["cagr_pct"])

    def test_missing_full_report_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"report.json"
            path.write_text(json.dumps({"experiment_id":"AA-PREDICT-004",
                "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
                "decision_authorized":False,"split":"validation"}))
            with self.assertRaisesRegex(ValueError,"complete"):
                verify_report(path,"validation")

    def test_complete_report_parity(self):
        p=prices()
        with tempfile.TemporaryDirectory() as td:
            va=Path(td)/"v.json";te=Path(td)/"t.json"
            va.write_text(json.dumps(report(p,"validation")))
            te.write_text(json.dumps(report(p,"test")))
            out=run(va,te,p)
            self.assertFalse(out["decision_authorized"])
            self.assertEqual(set(out["results"]),{"validation","test"})
            for period in ("validation","test"):
                for arm in SELECTED:
                    original=json.loads((va if period=="validation" else te).read_text())["nonoverlapping_monthly_paper_buy_baskets"][arm]
                    new=out["results"][period]["paper_portfolio_sensitivity"][arm]["equal_stock"]["25bps"]
                    self.assertAlmostEqual(new["cagr_pct"],original["cagr_pct"])

if __name__=="__main__":
    unittest.main()
