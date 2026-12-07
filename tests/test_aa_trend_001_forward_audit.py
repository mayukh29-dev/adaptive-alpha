"""AA-TREND-001 forward audit smoke tests using hash-verifiable mock ledgers."""
import tempfile
import unittest
from pathlib import Path
from research.v10_forward import write_once
from research.aa_trend_001_forward_audit import evaluate

class TrendAuditTests(unittest.TestCase):
    def test_empty_ledger_is_not_predictive_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            out=evaluate(td,min_dates=12)
            self.assertEqual(out["status"],"NOT_ENOUGH_FORWARD_EVIDENCE")
            self.assertEqual(out["matured_signal_dates"],0)
            self.assertIsNone(out["summary"])
            self.assertFalse(out["decision_authorized"])

    def test_matching_ledger_reports_accuracy_and_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            rows=[{"ticker":f"T{i:03d}","predicted_excess_21d":0.01 if i<6 else -0.01}
                  for i in range(12)]
            snap=write_once(root/"snapshots"/"2026-12-31.json",{
                "status":"FROZEN_FORWARD_OBSERVATION",
                "protocol_version":"v10-recovery-forward-1.0",
                "label_horizon_sessions":21,
                "signal_date":"2026-12-31","rows":rows})
            outcomes=[{"ticker":f"T{i:03d}","realized_excess_21d":0.01 if i<8 else -0.01}
                      for i in range(12)]
            write_once(root/"outcomes"/"2026-12-31.json",{
                "status":"MATURED_OBSERVATION",
                "protocol_version":"v10-recovery-forward-1.0",
                "source_snapshot_hash":snap["record_hash"],
                "signal_date":"2026-12-31","maturity_date":"2027-02-02",
                "rows":outcomes})
            out=evaluate(root,min_dates=12)
            self.assertEqual(out["matured_signal_dates"],1)
            self.assertAlmostEqual(out["months"][0]["directional_accuracy"],10/12)
            self.assertAlmostEqual(out["months"][0]["always_positive_accuracy"],8/12)
            self.assertFalse(out["decision_authorized"])

    def test_wrong_snapshot_hash_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            rows=[{"ticker":f"T{i:03d}","predicted_excess_21d":.01}
                  for i in range(12)]
            write_once(root/"snapshots"/"2026-12-31.json",{
                "status":"FROZEN_FORWARD_OBSERVATION",
                "protocol_version":"v10-recovery-forward-1.0",
                "label_horizon_sessions":21,
                "signal_date":"2026-12-31","rows":rows})
            write_once(root/"outcomes"/"2026-12-31.json",{
                "status":"MATURED_OBSERVATION",
                "protocol_version":"v10-recovery-forward-1.0",
                "source_snapshot_hash":"bad",
                "signal_date":"2026-12-31",
                "rows":[{"ticker":f"T{i:03d}","realized_excess_21d":.01}
                        for i in range(12)]})
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                evaluate(root)

if __name__=="__main__":
    unittest.main()
