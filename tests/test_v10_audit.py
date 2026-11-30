"""Independent, synthetic regression checks for price/sector audit utilities."""
import unittest
import numpy as np
import pandas as pd

from research.v10_price_integrity import price_flags, coverage
from research.v10_sector_attribution import audit_sector_attribution


class AuditTests(unittest.TestCase):
    def test_price_flags_not_forward_filled(self):
        days=pd.bdate_range("2024-01-01",periods=5)
        prices=pd.DataFrame({"AAA":[100,100,150,np.nan,160],
                             "BBB":[10,10,10,10,10]},index=days)
        found=price_flags(prices, .30)
        self.assertEqual(len(found),1)
        self.assertEqual(found.iloc[0]["ticker"],"AAA")
        self.assertAlmostEqual(found.iloc[0]["daily_return_pct"],50)
        self.assertEqual(found.iloc[0]["status"],"UNREVIEWED")
        cov=coverage(prices)
        self.assertEqual(cov.loc[cov.ticker=="AAA","missing_or_nonpositive"].iloc[0],1)

    def test_sector_contribution_reconciliation(self):
        dates=["2025-01-31","2025-02-28"]
        sectors={f"T{i}":f"S{i//2}" for i in range(22)}
        entries=[]
        for day in dates:
            for i in range(22):
                entries.append({"signal_date":day,"ticker":f"T{i}",
                                "gross_portfolio_contribution_pp":0.1})
        contributions=pd.DataFrame(entries)
        # gross 2.2 pp minus 0.1 pp transaction cost = 2.1 net pp
        monthly=pd.DataFrame({"signal_date":dates,"strategy_return":[.021,.021],
                              "turnover":[1.,1.]})
        out,summary,years,meta=audit_sector_attribution(
            contributions,monthly,sectors,cost_bps=10.)
        self.assertEqual(len(out),22)
        self.assertEqual(len(summary),11)
        self.assertEqual(meta["months"],2)
        self.assertLess(meta["max_abs_reconciliation_error_pp"],1e-8)
        self.assertAlmostEqual(meta["gross_additive_contribution_pp"],4.4)
        self.assertEqual(years.year.nunique(),1)

    def test_failure_on_wrong_cost_or_unmatched_month(self):
        dates=["2025-01-31"]
        sectors={f"T{i}":f"S{i//2}" for i in range(22)}
        entries=pd.DataFrame([{"signal_date":dates[0],"ticker":f"T{i}",
                              "gross_portfolio_contribution_pp":.1}
                              for i in range(22)])
        m=pd.DataFrame({"signal_date":dates,"strategy_return":[.021],
                        "turnover":[1.]})
        with self.assertRaises(ValueError):
            audit_sector_attribution(entries,m,sectors,cost_bps=0.)
        with self.assertRaises(ValueError):
            audit_sector_attribution(entries,m.assign(signal_date="2024-12-31"),
                                     sectors,cost_bps=10.)


if __name__=="__main__":
    unittest.main()
