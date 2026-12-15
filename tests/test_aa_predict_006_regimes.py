"""Tests for AA-PREDICT-006 chronology, vintage availability and source integrity."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.aa_predict_006_regimes import (
    asof_market, compare_report, macro_regimes, prepare_panel, read_macro,
    run, validate_005,
)

def fixture():
    ix=pd.bdate_range("2020-01-01","2024-12-31")
    t=np.arange(len(ix),dtype=float)
    p=pd.DataFrame({"SPY":100*np.exp(.0002*t)},index=ix)
    for k in range(10):
        p[f"T{k}"]=(20+k)*np.exp((.00015+.00002*k)*t+.01*np.sin(t/(12+k)))
    sectors={f"T{k}":f"Sector{k//2}" for k in range(10)}
    return p,sectors

def sample005(p):
    results={}
    months=list(pd.Series(p.index,index=p.index).groupby(p.index.to_period("M")).last())
    for split,year in (("validation",2021),("test",2023)):
        dates=([d for d in months if d.year==2021][-4:]+[d for d in months if d.year==2022][:4]) if split=="validation" else [d for d in months if d.year==year][:8]
        portfolio={}
        for arm in ("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge","v2_hybrid_rank"):
            monthly=[]
            for date in dates:
                i=p.index.get_loc(date)
                entry=p.index[i+1]
                exitday=p.index[i+21]
                monthly.append({"signal_date":str(date.date()),
                    "entry_date":str(entry.date()),"exit_date":str(exitday.date()),
                    "net_return":.01,"spy_return":.005,"turnover":1.})
            portfolio[arm]={"equal_stock":{"25bps":{"monthly":monthly}}}
        results[split]={"paper_portfolio_sensitivity":portfolio}
    return {"experiment_id":"AA-PREDICT-005",
            "status":"EXPLORATORY_ROBUSTNESS_AUDIT_ONLY",
            "decision_authorized":False,"results":results}

class RegimeTests(unittest.TestCase):
    def test_asof_features_unchanged_by_future_market(self):
        p,sectors=fixture()
        date="2021-12-31"
        a=asof_market(p,[date],sectors)
        changed=p.copy()
        changed.loc["2022-01-03":,"SPY"]*=.25
        changed.loc["2022-01-03":,"T1"]*=3
        b=asof_market(changed,[date],sectors)
        self.assertEqual(a,b)
        self.assertEqual(a[date]["trend"],"SIDEWAYS")

    def test_asof_macro_publication_not_observation(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"macro.csv"
            path.write_text("available_date,cpi_yoy_pct,policy_rate_pct\n"
                            "2021-01-01,1.5,0.25\n"
                            "2022-03-16,7.9,0.5\n"
                            "2022-09-21,8.3,3.25\n")
            source=read_macro(path)
            s=macro_regimes(source,["2022-03-15","2022-03-16","2022-09-20","2022-09-21"])
            self.assertEqual(s["2022-03-15"]["inflation"],"LOW_INFLATION")
            self.assertEqual(s["2022-03-16"]["inflation"],"HIGH_INFLATION")
            self.assertEqual(s["2022-09-20"]["policy"],"NOT_TIGHTENING")
            self.assertEqual(s["2022-09-21"]["policy"],"TIGHTENING")

    def test_missing_macro_is_explicitly_unavailable(self):
        p,sectors=fixture()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"audit.json"
            path.write_text(json.dumps(sample005(p)))
            out=run(path,p,sectors)
            self.assertIsNone(out["asof_macro_features"])
            self.assertFalse(out["macro_data_available"])
            self.assertFalse(out["decision_authorized"])
            self.assertEqual(out["analysis"]["validation"]["v2_hybrid_rank"]["all"]["months"],8)

    def test_reject_bad_provenance(self):
        p=sample005(fixture()[0])
        p["decision_authorized"]=True
        with self.assertRaisesRegex(ValueError,"development-only"):
            validate_005(p)

    def test_macro_duplicate_publication_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"macro.csv"
            path.write_text("available_date,cpi_yoy_pct,policy_rate_pct\n"
                            "2022-01-01,5.0,1.0\n2022-01-01,5.1,1.0\n")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                read_macro(path)

    def test_market_missing_price_rejected(self):
        p,sectors=fixture()
        changed=p.copy()
        changed.at[pd.Timestamp("2021-12-31"),"SPY"]=np.nan
        with self.assertRaisesRegex(ValueError,"benchmark"):
            asof_market(changed,["2021-12-31"],sectors)

if __name__=="__main__":
    unittest.main()
