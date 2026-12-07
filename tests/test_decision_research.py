"""Decision research v0.1 requires reliable data and never authorizes trades."""
import unittest
from datetime import date
from decision_research import classify

TODAY=date(2026,12,7)
def sample(**changes):
    d={"momentum":80.0,"recovery":75.0,"hybrid":78.0,
       "return_63":15.0,"volatility_63":25.0,"drawdown_126":-12.0,
       "date":"2026-12-04","version":"price-signals-1.0"}
    d.update(changes)
    return d

class DecisionTests(unittest.TestCase):
    def test_bullish_candidate_no_execution(self):
        out=classify(sample(),today=TODAY)
        self.assertEqual(out["candidate"],"BUY CANDIDATE")
        self.assertFalse(out["validated"])
        self.assertFalse(out["can_execute_trades"])

    def test_bearish_candidate(self):
        out=classify(sample(momentum=20,recovery=35,hybrid=26,return_63=-15),today=TODAY)
        self.assertEqual(out["candidate"],"AVOID CANDIDATE")

    def test_neutral(self):
        out=classify(sample(momentum=50,recovery=50,hybrid=50,return_63=0),today=TODAY)
        self.assertEqual(out["candidate"],"HOLD / WATCH")

    def test_high_risk_overrides_bullish(self):
        out=classify(sample(volatility_63=80),today=TODAY)
        self.assertEqual(out["candidate"],"HOLD / WATCH")

    def test_stale_future_and_malformed_withheld(self):
        for d in (sample(date="2026-11-20"),sample(date="2026-12-09"),
                  sample(version="fake"),sample(momentum=float("nan")),
                  sample(hybrid=79),None):
            with self.subTest(d=d):
                out=classify(d,today=TODAY)
                self.assertEqual(out["status"],"INSUFFICIENT_EVIDENCE")
                self.assertIsNone(out["candidate"])

    def test_missing_fields_fail_closed(self):
        out=classify({"momentum":80},today=TODAY)
        self.assertIsNone(out["candidate"])

if __name__=="__main__":
    unittest.main()
