"""Uniform rebasing is audited and does not alter the original history."""
import unittest
import numpy as np
import pandas as pd
from research.stage_v10_rebased_forward import align_history


class RebasedForwardTests(unittest.TestCase):
    def setUp(self):
        self.dates=pd.bdate_range("2026-10-01",periods=24)
        self.old=pd.Series(np.linspace(20,40,24),index=self.dates)
        future=pd.bdate_range(self.dates[-1]+pd.Timedelta(days=1),periods=2)
        self.vendor=pd.concat([self.old*.96,
                               pd.Series([40.4,41.],index=future)])

    def test_uniform_rebase_keeps_entire_history_on_one_scale(self):
        original=self.old.copy()
        merged,audit=align_history(self.old,self.vendor,"AAA")
        self.assertAlmostEqual(audit["rebase_factor"],.96)
        np.testing.assert_allclose(merged.loc[self.dates],self.old*.96)
        pd.testing.assert_series_equal(self.old,original)
        self.assertEqual(audit["new_sessions"],2)

    def test_nonuniform_rebase_blocks(self):
        vendor=self.vendor.copy()
        vendor.loc[self.dates[0]]*=.98
        with self.assertRaisesRegex(ValueError,"uniform"):
            align_history(self.old,vendor,"AAA")

    def test_large_factor_blocks_even_if_constant(self):
        vendor=self.vendor*.8
        with self.assertRaisesRegex(ValueError,"human review"):
            align_history(self.old,vendor,"AAA")

if __name__=="__main__":
    unittest.main()
