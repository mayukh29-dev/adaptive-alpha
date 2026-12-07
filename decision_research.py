"""Adaptive Alpha Decision Research v0.1: explainable TECHNICAL-ONLY candidates.

Deliberately separate from frozen V10 Recovery and its forward ledger.
This is NOT a validated or personalized Buy/Hold/Sell model. Labels are
hypotheses for the subsequent 21-session replay, not trading instructions.
A stock without fresh, complete, finite price evidence is never rated.
Quality, valuation and calibrated forecast probabilities are unavailable.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from math import isfinite

VERSION="decision-research-0.1"
SOURCE_VERSION="price-signals-1.0"
HORIZON_SESSIONS=21
MAX_CALENDAR_AGE_DAYS=5
VALID_CANDIDATES={"BUY CANDIDATE","HOLD / WATCH","AVOID CANDIDATE"}


def classify(scores, *, today=None):
    """Return explicit research status and rationale; no execution permission."""
    def withheld(reason):
        return {"version":VERSION,"status":"INSUFFICIENT_EVIDENCE",
                "candidate":None,"reasons":[reason],"horizon_sessions":HORIZON_SESSIONS,
                "validated":False,"can_execute_trades":False,
                "inputs":None}
    if not isinstance(scores,dict):
        return withheld("Technical price history is unavailable.")
    if scores.get("version")!=SOURCE_VERSION:
        return withheld("Technical scoring version does not match this policy.")
    try:
        asof=date.fromisoformat(scores["date"])
        current=today or datetime.now(timezone.utc).date()
        if not isinstance(current,date):
            return withheld("Invalid current date.")
        days=(current-asof).days
        if days<0 or days>MAX_CALENDAR_AGE_DAYS:
            return withheld("Adjusted daily price data is stale or dated in the future.")
        keys=("momentum","recovery","hybrid","return_63","volatility_63","drawdown_126")
        values={key:float(scores[key]) for key in keys}
        if not all(isfinite(v) for v in values.values()):
            return withheld("Technical inputs contain missing or invalid values.")
        m,r,h=values["momentum"],values["recovery"],values["hybrid"]
        v=values["volatility_63"]
        if not all(0<=val<=100 for val in (m,r,h)) or v<0 or values["drawdown_126"]>0:
            return withheld("Technical scores or volatility are outside valid ranges.")
        if abs(h-(0.6*m+0.4*r))>1e-6:
            return withheld("Hybrid score disagrees with the frozen 60/40 technical specification.")
    except (KeyError,TypeError,ValueError,OverflowError):
        return withheld("Technical input fields are missing or malformed.")

    ret=values["return_63"]
    high_risk=v>=65 or values["drawdown_126"]<=-45
    # Fixed preregistration candidates, NOT tuned on historical results.
    if high_risk:
        candidate="HOLD / WATCH"
        reasons=["Elevated historical volatility or drawdown overrides positive trend evidence."]
    elif h>=70 and m>=60 and r>=55 and ret>0:
        candidate="BUY CANDIDATE"
        reasons=["Momentum, recovery and standard hybrid all meet the preregistered positive technical conditions."]
    elif h<40 and m<45 and ret<0:
        candidate="AVOID CANDIDATE"
        reasons=["Weak momentum, hybrid and trailing return meet the preregistered negative technical conditions."]
    else:
        candidate="HOLD / WATCH"
        reasons=["Signals do not jointly meet the positive or negative technical candidate criteria."]
    if v>=40:
        reasons.append("High 63-session annualized volatility warrants caution.")
    reasons.append("Fundamentals, valuation, forecast calibration, trading costs and portfolio holdings are not evaluated.")
    return {
        "version":VERSION,
        "status":"EXPERIMENTAL_TECHNICAL_ONLY",
        "candidate":candidate,
        "reasons":reasons,
        "horizon_sessions":HORIZON_SESSIONS,
        "validated":False,
        "can_execute_trades":False,
        "asof":str(asof),
        "inputs":values,
        "rule":{
            "positive":"hybrid>=70 AND momentum>=60 AND recovery>=55 AND return_63>0",
            "negative":"hybrid<40 AND momentum<45 AND return_63<0",
            "risk_veto":"volatility_63>=65 OR drawdown_126<=-45",
        },
    }
