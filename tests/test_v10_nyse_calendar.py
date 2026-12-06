"""Exchange schedule tests with synthetic NYSE calendars; no network needed."""
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
import pandas as pd
from research.v10_nyse_calendar import readiness, assert_complete_signal_session


def fake_schedule(start,end):
    dates=pd.bdate_range(pd.Timestamp(start),pd.Timestamp(end))
    # Fake Christmas holiday, and a simulated early close on Christmas Eve.
    dates=dates[dates!=pd.Timestamp("2026-12-25")]
    if len(dates)==0:
        return pd.DataFrame(columns=["market_open","market_close"],index=dates)
    closes=[]
    for d in dates:
        local_hour=13 if d==pd.Timestamp("2026-12-24") else 16
        closes.append(pd.Timestamp(d.date()).tz_localize("America/New_York")+
                      pd.Timedelta(hours=local_hour))
    return pd.DataFrame({"market_open":[c-pd.Timedelta(hours=6.5) for c in closes],
                         "market_close":closes},index=dates)


class CalendarTests(unittest.TestCase):
    @patch("research.v10_nyse_calendar.nyse_schedule",side_effect=fake_schedule)
    def test_sunday_has_no_new_completed_session(self, _):
        result=readiness(datetime(2026,12,6,14,tzinfo=timezone.utc),"2026-12-04")
        self.assertEqual(result["status"],"NO_COMPLETED_NEW_SESSION")
        self.assertEqual(result["latest_completed_session"],"2026-12-04")

    @patch("research.v10_nyse_calendar.nyse_schedule",side_effect=fake_schedule)
    def test_monday_before_close_is_not_new_session(self,_):
        result=readiness(datetime(2026,12,7,18,tzinfo=timezone.utc),"2026-12-04")
        self.assertEqual(result["status"],"NO_COMPLETED_NEW_SESSION")

    @patch("research.v10_nyse_calendar.nyse_schedule",side_effect=fake_schedule)
    def test_monday_after_buffer_new_session(self,_):
        result=readiness(datetime(2026,12,7,23,30,tzinfo=timezone.utc),"2026-12-04")
        self.assertEqual(result["status"],"NEW_SESSION_DUE")
        self.assertEqual(result["latest_completed_session"],"2026-12-07")

    @patch("research.v10_nyse_calendar.nyse_schedule",side_effect=fake_schedule)
    def test_early_close_requires_buffer(self,_):
        day="2026-12-24"
        with self.assertRaisesRegex(ValueError,"settlement"):
            assert_complete_signal_session(day,datetime(2026,12,24,19,0,tzinfo=timezone.utc),
                                          require_month_end=False)
        self.assertEqual(assert_complete_signal_session(
            day,datetime(2026,12,24,21,tzinfo=timezone.utc),False),
            pd.Timestamp(day))

    @patch("research.v10_nyse_calendar.nyse_schedule",side_effect=fake_schedule)
    def test_rejects_holiday_and_midmonth(self,_):
        with self.assertRaisesRegex(ValueError,"not a scheduled"):
            assert_complete_signal_session("2026-12-25",
                datetime(2026,12,26,2,tzinfo=timezone.utc))
        with self.assertRaisesRegex(ValueError,"not NYSE month-end"):
            assert_complete_signal_session("2026-12-04",
                datetime(2026,12,6,14,tzinfo=timezone.utc))
        assert_complete_signal_session("2026-12-31",
            datetime(2027,1,1,0,tzinfo=timezone.utc))

if __name__=="__main__":
    unittest.main()
