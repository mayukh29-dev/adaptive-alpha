"""Paired difference checks for AA-QMR-001 historical diagnostic module."""
import unittest
import numpy as np
import pandas as pd
from research.aa_qmr_001_pairwise import diagnostics,block_bootstrap_mean

class PairedAuditTests(unittest.TestCase):
    def test_block_resampling_reproducible_and_constant(self):
        first=block_bootstrap_mean(np.ones(24)*2,seed=99)
        second=block_bootstrap_mean(np.ones(24)*2,seed=99)
        self.assertEqual(first,second)
        np.testing.assert_allclose(first,[2,2],atol=1e-12)

    def test_unmatched_dates_raise(self):
        a=pd.DataFrame({"signal_date":pd.to_datetime(["2023-01-31"]*6),
                         "next_date":pd.to_datetime(["2023-02-28"]*6),
                         "spy_return":[0.01]*6,
                         "net_comparable":[0.02]*6})
        b=a.copy()
        b.loc[0,"signal_date"]=pd.Timestamp("2023-02-01")
        with self.assertRaisesRegex(ValueError,"Unmatched"):
            diagnostics({"original_recovery_v10":a,
                         "original_momentum":b,
                         "original_hybrid":a})

    def test_all_identical_returns_diff_zero(self):
        dates=pd.date_range("2023-01-31",periods=10,freq="ME")
        df=pd.DataFrame({
            "signal_date":dates,
            "next_date":dates+pd.Timedelta(days=1),
            "spy_return":np.zeros(10),
            "net_comparable":np.linspace(-.02,.03,10)})
        out=diagnostics({name:df.copy() for name in
                         ("original_recovery_v10","original_momentum","original_hybrid")})
        for result in out.values():
            self.assertAlmostEqual(result["mean_monthly_net_difference_pp"],0)
            self.assertAlmostEqual(result["fraction_months_a_ahead"],0)

if __name__=="__main__":
    unittest.main()
