"""Read-only monitoring tests with deterministic calendar and provenance."""
import json
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

from research.v10_refresh_monitor import run,unique_write


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,6,16,0,tzinfo=timezone.utc)

    def test_no_new_session_creates_log_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("research.v10_refresh_monitor.evaluate",
                       return_value={"status":"NO_COMPLETED_NEW_SESSION"}):
                code,result=run(root,root,root/"reports",self.now)
            self.assertEqual(code,0)
            self.assertEqual(result["status"],"NO_COMPLETED_NEW_SESSION")
            self.assertTrue(Path(result["report_path"]).exists())

    def test_new_session_is_actionable_not_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("research.v10_refresh_monitor.evaluate",
                       return_value={"status":"NEW_SESSION_DUE"}):
                code,result=run(root,root,root/"reports",self.now)
            self.assertEqual(code,3)
            self.assertEqual(result["status"],"NEW_SESSION_DUE")

    def test_parent_hash_failure_returns_error_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("research.v10_refresh_monitor.evaluate",
                       side_effect=ValueError("Parent file changed")):
                code,result=run(root,root,root/"reports",self.now)
            self.assertEqual(code,2)
            self.assertEqual(result["status"],"MONITOR_ERROR")
            self.assertIn("Parent file changed",result["error"])

    def test_never_overwrites_existing_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            unique_write(root,{"status":"ONE"},self.now)
            with self.assertRaises(FileExistsError):
                unique_write(root,{"status":"TWO"},self.now)


if __name__=="__main__":
    unittest.main()
