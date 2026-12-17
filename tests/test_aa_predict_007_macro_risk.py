"""AA-PREDICT-007: as-of stock risk, fixed-gate portfolio replay and lineage."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from research import aa_predict_007_macro_risk as m


def price_fixture():
    idx=pd.bdate_range("2020-01-01","2023-12-31")
    t=np.arange(len(idx),dtype=float)
    return pd.DataFrame({
        "SPY":100*np.exp(.0002*t),
        "AAA":20*np.exp(.0004*t+.03*np.sin(t/7)),
        "BBB":30*np.exp(.0001*t+.01*np.sin(t/5)),
    },index=idx)


class RiskTests(unittest.TestCase):
    def test_asof_not_changed_by_future(self):
        p=price_fixture()
        r=m.asof_stock_risk(p,[("2022-01-31","AAA")])
        modified=p.copy()
        modified.loc["2022-02-01":,"AAA"]*=15
        self.assertEqual(r,m.asof_stock_risk(modified,[("2022-01-31","AAA")]))

    def test_cap_keeps_unused_cash(self):
        rows=[{"ticker":"AAA","candidate":m.LABEL,"signal_date":"2022-01-31"},
              {"ticker":"BBB","candidate":m.LABEL,"signal_date":"2022-01-31"}]
        risk={("2022-01-31","AAA"):.2,("2022-01-31","BBB"):.9}
        self.assertAlmostEqual(sum(m.policy_weights(rows,risk,"baseline").values()),1.)
        self.assertAlmostEqual(sum(m.policy_weights(rows,risk,"max_10pct_name").values()),.2)
        self.assertEqual(m.policy_weights(rows,risk,"vol_80pct_exclusion"),{"AAA":1.})
        self.assertEqual(m.policy_weights(rows,risk,"vol_80pct_and_max_10pct_name"),{"AAA":.1})

    def test_policy_replay_no_future_signal_lookahead(self):
        p=price_fixture()
        ends=list(pd.Series(p.index,index=p.index).groupby(p.index.to_period("M")).last())
        dates=[x for x in ends if x.year==2022][:9]
        records=[]
        for d in dates:
            i=p.index.get_loc(d)
            entry=p.index[i+1]
            for arm in m.ARMS:
                for ticker in ("AAA","BBB"):
                    records.append({"signal_date":str(d.date()),"entry_date":str(entry.date()),
                                    "arm":arm,"ticker":ticker,"candidate":m.LABEL})
        risk=m.asof_stock_risk(p,[(r["signal_date"],r["ticker"]) for r in records])
        original=m.replay(records,p,risk,"v2_hybrid_ridge","baseline")
        capped=m.replay(records,p,risk,"v2_hybrid_ridge","max_10pct_name")
        self.assertEqual(original["months"],8)
        self.assertAlmostEqual(capped["mean_invested_fraction"],.2)
        self.assertLess(capped["mean_invested_fraction"],original["mean_invested_fraction"])

    def test_input_lineage_requires_all_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f"{i}.json" for i in range(4)]
            for path in paths:path.write_text("{}")
            with self.assertRaisesRegex(ValueError,"Invalid AA-PREDICT-004"):
                m.join_004_005_006(paths,price_fixture())

    def test_macro_unavailable_requires_output_marked(self):
        with self.assertRaisesRegex(ValueError,"authentic"):
            m.assert_006({"experiment_id":"AA-PREDICT-006","decision_authorized":True})

    def test_invalid_price_history_fails_closed(self):
        p=price_fixture()
        p.at[pd.Timestamp("2022-01-31"),"AAA"]=float("nan")
        with self.assertRaisesRegex(ValueError,"Incomplete eligible"):
            m.asof_stock_risk(p,[("2022-01-31","AAA")])


if __name__=="__main__":
    unittest.main()
