"""Synthetic ratio-pattern checks for V10 adjusted-close audit diagnostics."""
import unittest
import pandas as pd
import numpy as np
from research.diagnose_v10_revisions import ratio_diagnostics


class RevisionRatioTests(unittest.TestCase):
    def test_uniform_multiplicative_factor(self):
        dates=pd.bdate_range("2026-10-01",periods=25)
        old=pd.Series(np.linspace(20,40,25),index=dates)
        new=old*0.984
        d=ratio_diagnostics(old,new)
        self.assertEqual(d["overlap_days"],25)
        self.assertEqual(d["pattern"],"NEAR_CONSTANT_FACTOR")
        self.assertAlmostEqual(d["median_revision_pct"],-1.6,places=6)
        self.assertLess(d["max_deviation_from_constant_factor_pct"],1e-8)

    def test_nonconstant_revisions_are_not_explained_away(self):
        dates=pd.bdate_range("2026-10-01",periods=25)
        old=pd.Series(np.linspace(20,40,25),index=dates)
        new=old.copy()
        new.iloc[:12]*=.98
        new.iloc[12:]*=.99
        d=ratio_diagnostics(old,new)
        self.assertEqual(d["pattern"],"VARIABLE_FACTOR_REQUIRES_REVIEW")

    def test_insufficient_overlap_fails(self):
        a=pd.Series([20.,21.],index=pd.bdate_range("2026-10-01",periods=2))
        with self.assertRaisesRegex(ValueError,"Only"):
            ratio_diagnostics(a,a)


if __name__=="__main__":
    unittest.main()
