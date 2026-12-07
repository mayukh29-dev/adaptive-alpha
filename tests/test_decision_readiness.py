"""Readiness gates cannot authorize Buy/Hold/Sell or execution."""
import unittest
from datetime import datetime,timezone
from decision_readiness import evidence_gates

NOW=datetime(2026,12,7,12,tzinfo=timezone.utc)
STATUS={
    "schema":"adaptive-alpha-public-monitor-1",
    "symbols_verified":108,
    "monitor_status":"NO_COMPLETED_NEW_SESSION",
    "observed_utc":"2026-12-06T16:07:54+00:00",
}

class DecisionGateTests(unittest.TestCase):
    def test_no_evidence_blocks_everything(self):
        out=evidence_gates(None,None,now=NOW)
        self.assertEqual(out["status"],"RESEARCH_ONLY_NOT_AUTHORIZED")
        self.assertFalse(out["can_publish_buy_hold_sell"])
        self.assertFalse(out["can_execute_trades"])
        self.assertEqual(out["gates_passed"],0)

    def test_complete_monitor_is_not_predictive_validation(self):
        out=evidence_gates(STATUS,None,now=NOW)
        self.assertEqual(out["gates_passed"],1)
        self.assertFalse(out["can_publish_buy_hold_sell"])

    def test_stale_monitor_blocks(self):
        out=evidence_gates(STATUS,None,now=datetime(2026,12,11,tzinfo=timezone.utc))
        self.assertFalse(next(x for x in out["gates"] if x["id"]=="public_market_data")["passed"])

    def test_24_mature_forward_months_alone_do_not_authorize(self):
        from datetime import date
        observations=[{"signal_date":f"{y}-{m:02d}-28"}
                      for y in (2024,2025) for m in range(1,13)]
        report={"status":"FORWARD_OBSERVATION_ONLY",
                "matured_signal_dates":24,"observations":observations}
        out=evidence_gates(STATUS,report,now=NOW)
        self.assertTrue(next(x for x in out["gates"] if x["id"]=="prospective_observations")["passed"])
        self.assertFalse(out["can_publish_buy_hold_sell"])

    def test_every_attestation_still_cannot_authorize(self):
        observations=[{"signal_date":f"{y}-{m:02d}-28"}
                      for y in (2024,2025) for m in range(1,13)]
        report={"status":"FORWARD_OBSERVATION_ONLY",
                "matured_signal_dates":24,"observations":observations}
        out=evidence_gates(STATUS,report,now=NOW,
            price_audit_approved=True,point_in_time_universe_certified=True,
            independent_holdout_reviewed=True,execution_cost_audit_approved=True,
            risk_and_suitability_approved=True)
        self.assertEqual(out["gates_passed"],out["gates_total"])
        self.assertFalse(out["can_publish_buy_hold_sell"])
        self.assertFalse(out["can_execute_trades"])

    def test_duplicate_months_not_counted(self):
        report={"status":"FORWARD_OBSERVATION_ONLY","matured_signal_dates":24,
                "observations":[{"signal_date":"2026-01-30"}]*24}
        out=evidence_gates(STATUS,report,now=NOW)
        self.assertFalse(next(x for x in out["gates"] if x["id"]=="prospective_observations")["passed"])

if __name__=="__main__":
    unittest.main()
