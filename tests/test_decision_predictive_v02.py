"""Predictive v0.2 integration tests: compatibility, consensus, and no fabricated forecasts."""
import copy
import tempfile
import unittest
from datetime import date
from pathlib import Path

import prediction
import signals
from decision_predictive_v02 import from_legacy_artifact,from_frozen_v10_snapshot
from research.v10_forward import write_once,PROTOCOL_VERSION,FEATURES,WINDOW_MONTHS,ALPHA

TODAY=date(2026,12,7)
def scores():
    return {"date":"2026-12-04","version":signals.SIGNAL_VERSION,
            "momentum":80.0,"recovery":75.0,"hybrid":78.0,
            "return_63":15.0,"volatility_63":25.0,"drawdown_126":-12.0}

def artifact(value=0.03):
    models={}
    for key,names in prediction.FEATURES.items():
        models[key]={
            "feature_names":list(names),"research_gate_passed":True,
            "heldout_test":{"mae_excess_return_pp":7.0,"mean_rank_ic":0.01},
            "model":{"mean":[0.]*len(names),"std":[1.]*len(names),
                     "weights":[0.]*len(names),"intercept":value}}
    return {"model_version":prediction.MODEL_VERSION,"signal_version":signals.SIGNAL_VERSION,
            "label_horizon_sessions":21,
            "target":"21-session forward stock total return MINUS SPY total return (decimal)",
            "strategies":models}

class PredictiveBridgeTests(unittest.TestCase):
    def test_missing_artifact_abstains(self):
        result=from_legacy_artifact(scores(),None,today=TODAY)
        self.assertIsNone(result["candidate"])
        self.assertFalse(result["can_execute_trades"])

    def test_three_models_agree(self):
        result=from_legacy_artifact(scores(),artifact(),today=TODAY)
        self.assertEqual(result["candidate"],"BUY CANDIDATE")
        self.assertFalse(result["validated"])
        self.assertEqual(len(result["predicted_excess_21d"]),3)

    def test_conflicting_models_hold(self):
        a=artifact()
        a["strategies"]["hybrid"]["model"]["intercept"]=-0.03
        out=from_legacy_artifact(scores(),a,today=TODAY)
        self.assertEqual(out["candidate"],"HOLD / WATCH")

    def test_missing_research_gate_withholds(self):
        a=artifact()
        a["strategies"]["recovery"]["research_gate_passed"]=False
        result=from_legacy_artifact(scores(),a,today=TODAY)
        self.assertIsNone(result["candidate"])

    def test_stale_input_withholds(self):
        old=scores()
        old["date"]="2026-11-01"
        self.assertIsNone(from_legacy_artifact(old,artifact(),today=TODAY)["candidate"])

    def test_risk_veto(self):
        s=scores()
        s["volatility_63"]=80.0
        self.assertEqual(from_legacy_artifact(s,artifact(),today=TODAY)["candidate"],"HOLD / WATCH")

    def test_frozen_missing_or_wrong_date_withholds(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(from_frozen_v10_snapshot("NVDA",scores(),Path(td)/"absent.json",today=TODAY)["candidate"])
            rows=[{"ticker":f"T{i:03d}","predicted_excess_21d":0.03} for i in range(12)]
            write_once(Path(td)/"snapshot.json",{
                "protocol_version":PROTOCOL_VERSION,"status":"FROZEN_FORWARD_OBSERVATION",
                "signal_version":signals.SIGNAL_VERSION,"label_horizon_sessions":21,
                "signal_date":"2026-11-30","universe_size":107,
                "model":"recovery_ridge_rolling60","alpha":ALPHA,
                "training_window_months":WINDOW_MONTHS,
                "coefficients":{"feature_names":list(FEATURES)},"rows":rows})
            self.assertIsNone(from_frozen_v10_snapshot("T000",scores(),Path(td)/"snapshot.json",today=TODAY)["candidate"])

if __name__=="__main__":
    unittest.main()
