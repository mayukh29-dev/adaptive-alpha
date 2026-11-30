"""Synthetic checks for sector-matched V10 control construction."""
import unittest

import numpy as np
import pandas as pd

from research.v10_matched_benchmark import (
    FEATURE_NAMES, aligned_months, compare, eligible_on_date,
    portfolio_path, weights_for, recost_monthly,
)


class MatchedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.days=pd.to_datetime(["2024-01-31","2024-02-29","2024-03-28"])
        self.sectors={f"T{i:02d}":f"S{i//3:02d}" for i in range(33)}
        data={"SPY":[100.,102.,103.]}
        for i in range(33):
            data[f"T{i:02d}"]=[100.,102.+i/100,105.+i/50]
        self.prices=pd.DataFrame(data,index=self.days)
        self.features={
            f:pd.DataFrame(1.0,index=self.days,columns=list(self.sectors))
            for f in FEATURE_NAMES
        }
        self.log=pd.DataFrame({
            "signal_date":[str(self.days[0].date()),str(self.days[1].date())],
            "next_date":[str(self.days[1].date()),str(self.days[2].date())],
            "n_eligible":[33,33],
            "strategy_return":[.01,.02],
            "spy_return":[.02,.01],
            "turnover":[1.,.5],
        })

    def test_eligibility_and_equal_sector_weights(self):
        groups=eligible_on_date(self.days[0],self.days[1],
                                self.prices,self.features,self.sectors)
        self.assertEqual(len(groups),11)
        random_w=weights_for(groups,"random",np.random.default_rng(1))
        self.assertEqual(len(random_w),22)
        self.assertAlmostEqual(sum(random_w.values()),1.)
        basket_w=weights_for(groups,"eligible_basket")
        self.assertEqual(len(basket_w),33)
        self.assertAlmostEqual(sum(basket_w.values()),1.)

    def test_reproducible_random_and_conservative_cost(self):
        months=aligned_months(self.log,self.prices,self.features,self.sectors)
        first=portfolio_path(months,"random",10,seed=37)
        second=portfolio_path(months,"random",10,seed=37)
        pd.testing.assert_frame_equal(first,second)
        zero_cost=portfolio_path(months,"random",0,seed=37)
        self.assertTrue((first.strategy_return<zero_cost.strategy_return).all())
        eligible=portfolio_path(months,"eligible_basket",10)
        summary=compare(self.log,self.log.copy(),eligible,[first,second])
        self.assertEqual(summary["random_control"]["simulations"],2)
        self.assertEqual(summary["recovery_ml"]["months"],2)

    def test_cost_repricing_applies_to_model_and_baseline(self):
        monthly=self.log.copy()
        recost=recost_monthly(monthly,10.,25.)
        expected=monthly.strategy_return.to_numpy() - monthly.turnover.to_numpy()*.0015
        np.testing.assert_allclose(recost.strategy_return,expected)
        np.testing.assert_allclose(monthly.strategy_return,[.01,.02])
        with self.assertRaises(ValueError):
            recost_monthly(monthly,10.,-5.)
        with self.assertRaises(ValueError):
            recost_monthly(monthly.drop(columns="turnover"),10.,25.)

    def test_missing_future_price_is_not_silently_filtered(self):
        prices=self.prices.copy()
        prices.at[self.days[1],"T00"]=np.nan
        with self.assertRaisesRegex(ValueError,"unavailable at end"):
            eligible_on_date(self.days[0],self.days[1],
                             prices,self.features,self.sectors)

    def test_missing_signal_feature_eligibility_check(self):
        features={k:v.copy() for k,v in self.features.items()}
        features["recovery"].at[self.days[0],"T00"]=np.nan
        with self.assertRaisesRegex(ValueError,"eligibility differs"):
            aligned_months(self.log,self.prices,features,self.sectors)


if __name__=="__main__":
    unittest.main()
