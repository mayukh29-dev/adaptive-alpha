"""Versioned market-data lineage tests; no vendor networking."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

from research.v10_versioned_refresh import (
    verify_parent,validate_candidate,probe_new_spy_session,MANIFEST_NAME,FORMAT_VERSION,
    PROVENANCE_STATUS
)
from research.refresh_v10_history import sha256,write_csv


class VersionedRefreshTests(unittest.TestCase):
    def test_parent_legacy_hash_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            prices=pd.Series([20.,21.],index=pd.bdate_range("2026-11-03",periods=2))
            write_csv(prices,root/"SPY.csv")
            report={"status":"REVIEW_REQUIRED","dataset_status":PROVENANCE_STATUS,
                    "items":[{"ticker":"SPY","status":"STAGED",
                              "candidate_sha256":sha256(root/"SPY.csv")}]}
            (root/"provisional_rebase_manifest.json").write_text(json.dumps(report))
            verify_parent(root,["SPY"])
            write_csv(prices*2,root/"SPY.csv")
            with self.assertRaisesRegex(ValueError,"changed"):
                verify_parent(root,["SPY"])

    def test_candidate_uses_single_scale(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            idx=pd.bdate_range("2026-10-01",periods=30)
            old=pd.Series(np.linspace(30,50,len(idx)),index=idx)
            write_csv(old,root/"AAA.csv")
            appended=pd.bdate_range(idx[-1]+pd.Timedelta(days=1),periods=2)
            vendor=pd.concat([old*.99,pd.Series([49.9,50.1],index=appended)])
            result,audit=validate_candidate(root,vendor,"AAA",.05,5.)
            self.assertEqual(audit["new_sessions"],2)
            self.assertAlmostEqual(audit["rebase_factor"],.99,places=6)
            np.testing.assert_allclose(result.loc[idx],old*.99,rtol=1e-9)

    def test_no_new_spy_session_skips_full_refresh(self):
        from datetime import datetime, timezone
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            idx=pd.bdate_range("2026-11-25",periods=8)
            original=pd.Series(np.linspace(100,103,len(idx)),index=idx)
            write_csv(original,root/"SPY.csv")
            raw=pd.DataFrame({"Close":original.values},index=idx)
            probe=probe_new_spy_session(
                root,120,datetime(2026,12,6,14,0,tzinfo=timezone.utc),
                vendor_fetch=lambda ticker,start:raw)
            self.assertEqual(probe["status"],"NO_NEW_MARKET_SESSION")

    def test_new_spy_session_detected(self):
        from datetime import datetime, timezone
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            idx=pd.bdate_range("2026-11-24",periods=9)
            old=pd.Series(np.linspace(100,103,len(idx)-1),index=idx[:-1])
            write_csv(old,root/"SPY.csv")
            raw=pd.DataFrame({"Close":np.linspace(100,104,len(idx))},index=idx)
            probe=probe_new_spy_session(
                root,120,datetime(2026,12,7,23,0,tzinfo=timezone.utc),
                vendor_fetch=lambda ticker,start:raw)
            self.assertEqual(probe["status"],"NEW_MARKET_SESSION_AVAILABLE")

    def test_parent_versioned_hash_check(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p=pd.Series([100.],index=[pd.Timestamp("2026-12-04")])
            write_csv(p,root/"SPY.csv")
            data={"format_version":FORMAT_VERSION,
                  "status":"REVIEW_REQUIRED",
                  "dataset_status":PROVENANCE_STATUS,
                  "items":[{"ticker":"SPY","status":"STAGED",
                            "candidate_sha256":sha256(root/"SPY.csv")}]}
            (root/MANIFEST_NAME).write_text(json.dumps(data))
            verify_parent(root,["SPY"])


if __name__=="__main__":
    unittest.main()
