"""Unit checks for safe staged historical price refresh."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

from research.refresh_v10_history import (
    compare_and_stage, read_prices, normalize_vendor, write_csv
)


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.days=pd.bdate_range("2026-11-02",periods=16)
        self.old=pd.Series(np.linspace(100.,115.,16),index=self.days)

    def test_safe_append_preserves_old_prices(self):
        newer=self.days.append(pd.bdate_range(self.days[-1]+pd.Timedelta(days=1),periods=3))
        vendor=pd.Series(np.linspace(100.,115.,16).tolist()+[116,117,118],index=newer)
        result,audit=compare_and_stage(self.old,vendor,"AAA",.005)
        pd.testing.assert_series_equal(result.loc[self.old.index],self.old)
        self.assertEqual(audit["new_sessions"],3)
        self.assertEqual(len(result),19)

    def test_revision_blocks(self):
        vendor=self.old.copy()
        vendor.iloc[3]*=1.04
        vendor.loc[self.days[-1]+pd.Timedelta(days=1)]=120.
        with self.assertRaisesRegex(ValueError,"revisions"):
            compare_and_stage(self.old,vendor,"AAA",.005)

    def test_zero_overlap_and_no_new_session_blocks(self):
        with self.assertRaisesRegex(ValueError,"overlapping"):
            compare_and_stage(self.old,self.old.tail(2),"AAA")
        with self.assertRaisesRegex(ValueError,"no new"):
            compare_and_stage(self.old,self.old,"AAA")

    def test_round_trip_correct_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"AAA.csv"
            write_csv(self.old,path)
            loaded=read_prices(path)
            np.testing.assert_allclose(loaded.values,self.old.values)
            self.assertEqual(list(pd.read_csv(path).columns),["date","adj_close"])

    def test_invalid_vendor_and_old_data_rejected(self):
        raw=pd.DataFrame({"Close":[100.,101.]},
                         index=pd.bdate_range("2026-11-02",periods=2))
        self.assertEqual(len(normalize_vendor(raw,"AAA")),2)
        with self.assertRaises(ValueError):
            normalize_vendor(raw.assign(Close=[100.,np.nan]),"AAA")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"AAA.csv"
            path.write_text("date,adj_close\n2026-11-02,100\n2026-11-02,101\n")
            with self.assertRaisesRegex(ValueError,"dates"):
                read_prices(path)


if __name__=="__main__":
    unittest.main()
