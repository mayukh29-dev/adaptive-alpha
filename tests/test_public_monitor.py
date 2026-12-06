"""Public monitor output must contain only allowlisted facts and refuse invalid data."""
import json
import unittest
from datetime import datetime,timezone

from public_monitor import prepare_public,validate_public


class PublicMonitorTests(unittest.TestCase):
    def setUp(self):
        self.raw={
            "status":"NO_COMPLETED_NEW_SESSION",
            "mode":"READ_ONLY_NO_VENDOR_DOWNLOAD",
            "evaluated_utc":"2026-12-06T16:05:16+00:00",
            "parent_directory":"C:\\Users\\private\\Downloads\\adaptive_alpha",
            "parent_manifest":"C:\\Users\\private\\manifest.json",
            "symbols_verified":108,
            "calendar":{
                "status":"NO_COMPLETED_NEW_SESSION",
                "parent_spy_date":"2026-12-04",
                "latest_completed_session":"2026-12-04",
                "next_session_after_parent":"2026-12-07",
            }
        }
        self.now=datetime(2026,12,6,17,tzinfo=timezone.utc)

    def test_public_schema_excludes_owner_paths(self):
        data=prepare_public(self.raw,b"test",self.now)
        encoded=json.dumps(data)
        self.assertNotIn("C:\\\\Users",encoded)
        self.assertNotIn("private",encoded)
        self.assertNotIn("parent_directory",encoded)
        self.assertEqual(data["symbols_verified"],108)
        self.assertEqual(validate_public(data),data)

    def test_rejects_incomplete_coverage(self):
        self.raw["symbols_verified"]=107
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            prepare_public(self.raw,b"test",self.now)

    def test_rejects_spurious_extra_fields(self):
        good=prepare_public(self.raw,b"test",self.now)
        good["local_path"]="C:/Users/private"
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            validate_public(good)

    def test_error_does_not_publish_local_details(self):
        self.raw={"status":"MONITOR_ERROR","mode":"READ_ONLY_NO_VENDOR_DOWNLOAD",
                  "evaluated_utc":"2026-12-06T16:05:16+00:00",
                  "error":"C:/Users/private/secret"}
        published=prepare_public(self.raw,b"test",self.now)
        self.assertNotIn("private",json.dumps(published))
        self.assertEqual(published["monitor_status"],"MONITOR_ERROR")


if __name__=="__main__":
    unittest.main()
