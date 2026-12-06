"""Unit tests for frozen forward-record semantics; no local price vendor needed."""
import copy
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from research.v10_forward import (
    PROTOCOL_VERSION, HORIZON, assert_recent_asof, assert_month_end_signal, canonical_bytes,
    digest, read_verified, settle_record, summarize_outcomes, write_once,
)


class ForwardLedgerTests(unittest.TestCase):
    def setUp(self):
        self.today=datetime(2026,11,30,20,0,tzinfo=timezone.utc)

    def test_write_once_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/"2026-11-27.json"
            saved=write_once(target,{"signal_date":"2026-11-27","value":12})
            self.assertEqual(saved["record_hash"],digest({"signal_date":"2026-11-27","value":12}))
            self.assertEqual(read_verified(target)["value"],12)
            with self.assertRaises(FileExistsError):
                write_once(target,{"value":13})
            modified=target.read_text().replace("12","13")
            target.write_text(modified)
            with self.assertRaisesRegex(ValueError,"hash"):
                read_verified(target)

    def test_midmonth_snapshot_rejected(self):
        with self.assertRaisesRegex(ValueError,"not a business-month-end"):
            assert_month_end_signal(pd.Timestamp("2026-12-04"))
        self.assertEqual(assert_month_end_signal(pd.Timestamp("2026-12-31")),
                         pd.Timestamp("2026-12-31"))

    def test_stale_and_future_data_rejected(self):
        dates=pd.bdate_range("2026-11-10",periods=3)
        frame=pd.DataFrame({"SPY":[100,101,102]},index=dates)
        with self.assertRaisesRegex(ValueError,"old"):
            assert_recent_asof(frame,self.today)
        current=pd.DataFrame({"SPY":[100]},index=[pd.Timestamp("2026-12-01")])
        with self.assertRaisesRegex(ValueError,"after"):
            assert_recent_asof(current,self.today)

    def test_settlement_waits_for_21_sessions_and_no_future_leak(self):
        days=pd.bdate_range("2026-10-01",periods=HORIZON+2)
        prices=pd.DataFrame({"SPY":np.linspace(100,110,len(days)),
                             "AAA":np.linspace(50,60,len(days))},index=days)
        snap={
            "record_hash":"testhash","protocol_version":PROTOCOL_VERSION,
            "signal_date":str(days[0].date()),"spy_signal_adjusted_close":100.0,
            "rows":[{"ticker":"AAA","sector":"Utilities",
                     "signal_adjusted_close":50.0,
                     "predicted_excess_21d":.04,
                     "ml_selected":True,"simple_selected":False}]
        }
        early=prices.iloc[:HORIZON]
        with self.assertRaisesRegex(ValueError,"21 complete"):
            settle_record(snap,early,self.today)
        matured=settle_record(snap,prices,self.today)
        self.assertEqual(matured["status"],"MATURED_OBSERVATION")
        self.assertEqual(matured["source_snapshot_hash"],"testhash")
        with self.assertRaisesRegex(ValueError,"before today's"):
            settle_record(snap,prices,datetime.combine(
                days[HORIZON].date(),datetime.min.time(),tzinfo=timezone.utc))

    def test_summary_checks_linked_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            snapshot={
                "protocol_version":PROTOCOL_VERSION,
                "signal_date":"2026-10-01",
                "rows":[],
            }
            saved=write_once(base/"snapshots"/"2026-10-01.json",snapshot)
            outcome={
                "source_snapshot_hash":saved["record_hash"],
                "signal_date":"2026-10-01",
                "maturity_date":"2026-10-30",
                "rows":[
                    {"ticker":f"T{i}","predicted_excess_21d":i*.001,
                     "realized_excess_21d":i*.002,
                     "ml_selected":i<2,"simple_selected":i>=8}
                    for i in range(10)
                ]
            }
            write_once(base/"outcomes"/"2026-10-01.json",outcome)
            s=summarize_outcomes(base/"snapshots",base/"outcomes")
            self.assertEqual(s["matured_signal_dates"],1)
            self.assertGreater(s["observations"][0]["rank_ic"],.9)
            out=base/"outcomes"/"2026-10-01.json"
            record=read_verified(out)
            record.pop("record_hash")
            record["source_snapshot_hash"]="wrong"
            out.unlink()
            write_once(out,record)
            with self.assertRaisesRegex(ValueError,"source hash mismatch"):
                summarize_outcomes(base/"snapshots",base/"outcomes")


if __name__=="__main__":
    unittest.main()
