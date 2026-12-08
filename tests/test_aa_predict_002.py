"""AA-PREDICT-002 formula and temporal integrity tests."""
import unittest

import numpy as np
import pandas as pd

from research.aa_predict_002 import (
    ARMS, build_features, make_rows, fit_ridge, predict_ridge,
    fit_logistic, predict_logistic, train_and_predict, labels_for,
    evaluate_rows, summarize,
)

def synthetic_panel():
    days=pd.bdate_range("2017-01-02","2022-03-31")
    t=np.arange(len(days),dtype=float)
    data={"SPY":100*np.exp(0.00015*t)}
    for i in range(12):
        data[f"S{i:02d}"]=(50+i)*np.exp((0.00010+0.00003*i)*t+
                              0.05*np.sin(t/(35+i)+i))
    return pd.DataFrame(data,index=days)

class FormulaRedesignTests(unittest.TestCase):
    def test_future_changes_cannot_change_earlier_features(self):
        p=synthetic_panel()
        earlier=build_features(p)
        changed=p.copy()
        changed.loc["2021-01-01":,"S00"]*=2
        revised=build_features(changed)
        for name in earlier:
            self.assertAlmostEqual(
                float(earlier[name].at[pd.Timestamp("2020-12-31"),"S00"]),
                float(revised[name].at[pd.Timestamp("2020-12-31"),"S00"]),
            )

    def test_matured_labels_and_split_edges(self):
        p=synthetic_panel()
        rows=make_rows(p,build_features(p))
        self.assertGreater(len(rows),100)
        out=evaluate_rows(rows,split="validation",min_months=12,train_months=24)
        for arm,months in out.items():
            self.assertGreater(len(months),0)
            self.assertTrue(all(m["train_last_maturity_date"]<=m["signal_date"] for m in months))
            self.assertTrue(all(m["signal_date"].startswith(("2021","2022")) for m in months))
        s=summarize(out)
        self.assertEqual(set(s),set(ARMS))

    def test_ridge_and_logistic_stable(self):
        rng=np.random.default_rng(45)
        x=rng.normal(size=(150,4))
        y=.3*x[:,0]+rng.normal(0,.2,size=150)
        r=predict_ridge(fit_ridge(x,y),x[:5])
        self.assertEqual(r.shape,(5,))
        prob=predict_logistic(fit_logistic(x,y),x[:5])
        self.assertTrue(np.isfinite(prob).all())
        self.assertTrue(((prob>=0)&(prob<=1)).all())

    def test_rank_labels_not_truncated(self):
        labels=labels_for("v2_hybrid_rank",np.arange(20,dtype=float))
        self.assertEqual(sum(labels=="BUY CANDIDATE"),4)
        self.assertEqual(sum(labels=="AVOID CANDIDATE"),4)
        self.assertEqual(sum(labels=="HOLD / WATCH"),12)

    def test_unmatured_future_labels_cannot_leak(self):
        p=synthetic_panel()
        rows=make_rows(p,build_features(p))
        out=evaluate_rows(rows,split="validation",min_months=12,train_months=24)
        for months in out.values():
            for item in months:
                self.assertLessEqual(item["train_last_maturity_date"],item["signal_date"])

    def test_missing_maturity_price_is_not_filtered(self):
        p=synthetic_panel()
        date=pd.Timestamp("2021-01-29")
        end_idx=p.index.get_loc(date)+21
        p.loc[p.index[end_idx],"S00"]=np.nan
        with self.assertRaisesRegex(ValueError,"future price missing"):
            make_rows(p,build_features(p))

if __name__=="__main__":
    unittest.main()
