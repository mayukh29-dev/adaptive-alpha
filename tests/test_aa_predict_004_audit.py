"""AA-PREDICT-004: no forward leakage, agreement, sector and execution audits."""
import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from research.aa_predict_004_audit import (
    ARMS, BUY, HOLD, AVOID, agreement, prediction_records, paper_baskets,
    selection_metrics,
)
from research.aa_predict_002 import build_features, make_rows


def prices():
    ix=pd.bdate_range("2017-01-02","2022-05-31")
    t=np.arange(len(ix),dtype=float)
    data={"SPY":100*np.exp(.00018*t)}
    for k in range(12):
        data[f"S{k:02}"]=(30+k)*np.exp((.00012+k*.000025)*t+
                  .07*np.sin(t/(22+k)+k))
    return pd.DataFrame(data,index=ix)


class Predict004Tests(unittest.TestCase):
    def test_agreement_abstains(self):
        ranks=[BUY,AVOID,BUY,HOLD,AVOID]
        directions=[BUY,BUY,HOLD,AVOID,AVOID]
        self.assertEqual(agreement(ranks,directions).tolist(),
                         [BUY,HOLD,HOLD,HOLD,AVOID])

    def test_audit_same_rows_and_temporal_maturity(self):
        p=prices()
        rows=make_rows(p,build_features(p))
        sector={x:"A" if int(x[-2:])<6 else "B" for x in p if x!="SPY"}
        result=prediction_records(rows,p,sector,split="validation",min_months=12,train_months=24)
        self.assertGreater(len(result),100)
        for r in result:
            self.assertLessEqual(r["train_last_maturity_date"],r["signal_date"])
            self.assertEqual(r["candidate"] in (BUY,HOLD,AVOID),True)
        for arm in ARMS:
            audit=selection_metrics(result)[arm]
            self.assertGreater(audit["stock_months"],0)
            self.assertLessEqual(audit["coverage_fraction"],1.)
        basket=paper_baskets(result,p)
        self.assertEqual(set(basket),set(ARMS))
        self.assertTrue(all(x["periods"]>0 for x in basket.values()))
        self.assertTrue(all(x["first_entry"]<x["last_exit"] for x in basket.values()))

    def test_future_execution_price_missing_raises(self):
        p=prices()
        rows=make_rows(p,build_features(p))
        sector={x:"A" for x in p if x!="SPY"}
        signal=prediction_records(rows,p,sector,split="validation",min_months=12,train_months=24)
        # Any signal-date BUY at a future monthly entry must be audited, not silently omitted.
        chosen=next((r for r in signal if r["candidate"]==BUY and r["signal_date"]!=signal[-1]["signal_date"]),None)
        if chosen is None:self.skipTest("Synthetic fixture produced no BUY")
        damaged=p.copy()
        target=pd.Timestamp(chosen["entry_date"])
        damaged.at[target,chosen["ticker"]]=np.nan
        with self.assertRaisesRegex(ValueError,"missing execution period prices"):
            paper_baskets(signal,damaged)

    def test_no_buy_cash_and_flat_portfolio(self):
        ix=pd.bdate_range("2021-01-04","2021-07-31")
        p=pd.DataFrame({"SPY":100+np.arange(len(ix))*.1,"X":80+np.arange(len(ix))*.2},index=ix)
        ends=pd.Series(ix,index=ix).groupby(ix.to_period("M")).last()
        signal=[]
        for j,day in enumerate(ends[:5]):
            loc=p.index.get_loc(day)
            entry=p.index[loc+1]
            for arm in ARMS:
                signal.append({"arm":arm,"signal_date":str(day.date()),
                               "entry_date":str(entry.date()),"ticker":"X",
                               "candidate":HOLD,"sector":"A","actual_excess_21d":0.})
        result=paper_baskets(signal,p)
        for arm in ARMS:
            self.assertEqual(result[arm]["total_return_pct"],0.)
            self.assertEqual(result[arm]["cash_months"],4)

    def test_sector_count_reconciliation(self):
        data=[]
        for arm in ARMS:
            data.extend([
                {"arm":arm,"signal_date":"2021-01-29","sector":"Tech",
                 "ticker":"A","candidate":BUY,"actual_excess_21d":.1},
                {"arm":arm,"signal_date":"2021-01-29","sector":"Energy",
                 "ticker":"B","candidate":AVOID,"actual_excess_21d":-.1},
            ])
        out=selection_metrics(data)
        self.assertEqual(out["v2_hybrid_rank"]["matched_buy_avoid_months"],1)
        self.assertEqual(out["v2_hybrid_rank"]["mean_monthly_buy_minus_avoid_pp"],20.)
        self.assertEqual(out["v2_hybrid_rank"]["sector_buy_count_share"]["Tech"],1.)

if __name__=="__main__":
    unittest.main()
