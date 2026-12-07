"""AA-DECISION-002: integrate EXISTING predictive research without refitting.

Two distinct sources: (1) legacy excess-ridge-1.0 three-strategy artifact
using price-signals-1.0 on the same adjusted-close date; (2) immutable V10
Recovery monthly observation for the ticker, only AS OF that exact date.
They MUST NEVER be described as interchangeable models or blended together.

No artifact, failed per-strategy research gate, missing source, stale date,
bad input, inconsistent versions => no predictive candidate. V0.1 remains
available separately. No claim of independent holdout validation.
"""
from __future__ import annotations
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path

import numpy as np

import prediction
import signals
import decision_research

VERSION="decision-predictive-0.2"
STRATEGIES=("momentum","recovery","hybrid")
HORIZON=21
THRESHOLD=0.02  # pre-existing prediction.research_signal threshold
MAX_AGE_DAYS=5


def unavailable(reason,source):
    return {"version":VERSION,"status":"PREDICTION_UNAVAILABLE",
            "source":source,"candidate":None,"reasons":[reason],
            "validated":False,"can_execute_trades":False,
            "horizon_sessions":HORIZON}


def _asof(scores,today):
    if not isinstance(scores,dict) or scores.get("version")!=signals.SIGNAL_VERSION:
        raise ValueError("Incompatible or missing adjusted-close technical scores")
    asof=date.fromisoformat(scores["date"])
    now=today or datetime.now(timezone.utc).date()
    if not isinstance(now,date) or not 0 <= (now-asof).days <= MAX_AGE_DAYS:
        raise ValueError("Adjusted-price date is stale or in the future")
    for name in ("momentum","recovery","hybrid","return_63","volatility_63","drawdown_126"):
        if name not in scores or not isfinite(float(scores[name])):
            raise ValueError("Missing or invalid technical input")
    if not all(0<=float(scores[n])<=100 for n in ("momentum","recovery","hybrid")):
        raise ValueError("Invalid technical score")
    if abs(float(scores["hybrid"])-0.6*float(scores["momentum"])-0.4*float(scores["recovery"]))>1e-6:
        raise ValueError("Incompatible standard hybrid")
    return asof


def _candidate(excess):
    if excess>=THRESHOLD:
        return "BUY CANDIDATE"
    if excess<=-THRESHOLD:
        return "AVOID CANDIDATE"
    return "HOLD / WATCH"


def from_legacy_artifact(scores,artifact,*,today=None):
    source="legacy_excess_ridge_three_strategy"
    try:
        asof=_asof(scores,today)
        if not isinstance(artifact,dict):
            raise ValueError("No published trained three-strategy model artifact")
        if artifact.get("model_version")!=prediction.MODEL_VERSION or artifact.get("signal_version")!=signals.SIGNAL_VERSION:
            raise ValueError("Model and live feature specifications differ")
        if artifact.get("label_horizon_sessions")!=HORIZON:
            raise ValueError("Model horizon is not 21 sessions")
        if "21-session" not in str(artifact.get("target","")) or "SPY" not in str(artifact.get("target","")):
            raise ValueError("Forecast target is not certified as 21-session SPY excess return")
        by_strategy=artifact.get("strategies")
        if not isinstance(by_strategy,dict):
            raise ValueError("Trained strategy models are absent")
        forecasts={}
        diagnostics={}
        for key in STRATEGIES:
            record=by_strategy.get(key)
            if not isinstance(record,dict) or record.get("research_gate_passed") is not True:
                raise ValueError(f"{key} predictor is absent or failed its research gate")
            if record.get("feature_names")!=list(prediction.FEATURES[key]):
                raise ValueError(f"{key} training features do not match inference")
            heldout=record.get("heldout_test")
            if not isinstance(heldout,dict):
                raise ValueError(f"{key} research diagnostics are missing")
            x=prediction.features(scores["momentum"],scores["recovery"],key)
            predicted=prediction.predict_model(record["model"],x)
            if np.asarray(predicted).size!=1:
                raise ValueError(f"{key} yielded multiple forecasts")
            amount=float(np.asarray(predicted).reshape(-1)[0])
            if not isfinite(amount):
                raise ValueError(f"{key} returned a non-finite forecast")
            forecasts[key]=amount
            diagnostics[key]={"mae_excess_return_pp":heldout.get("mae_excess_return_pp"),
                              "mean_rank_ic":heldout.get("mean_rank_ic")}
        # Conservative consensus: positive/negative direction only if ALL
        # three pre-existing model predictions clear the existing 2pp threshold.
        # Hold otherwise. This is a NEW, untested ensemble decision policy.
        if all(x>=THRESHOLD for x in forecasts.values()):
            candidate="BUY CANDIDATE"
        elif all(x<=-THRESHOLD for x in forecasts.values()):
            candidate="AVOID CANDIDATE"
        else:
            candidate="HOLD / WATCH"
        technical=decision_research.classify(scores,today=today)
        if technical["status"]=="INSUFFICIENT_EVIDENCE":
            raise ValueError("Technical risk checks cannot be verified")
        if (float(scores["volatility_63"])>=65
                or float(scores["drawdown_126"])<=-45):
            candidate="HOLD / WATCH"
            reason="Elevated technical risk: directional candidate suppressed."
        else:
            reason="All three forecast models agree beyond ±2pp." if candidate!="HOLD / WATCH" else "Models disagree or their forecasts do not all clear the 2pp threshold."
        return {
            "version":VERSION,"source":source,"status":"EXPERIMENTAL_PREDICTIVE_RESEARCH",
            "candidate":candidate,"asof":str(asof),
            "horizon_sessions":HORIZON,"predicted_excess_21d":forecasts,
            "model_diagnostics":diagnostics,
            "threshold_excess_pp":THRESHOLD*100,
            "technical_v01_candidate":technical["candidate"],
            "reasons":[reason,
                       "Historical artifact gates are descriptive; this new consensus policy is NOT backtested or independently validated.",
                       "These are predicted returns relative to SPY, not probabilities of gain."],
            "validated":False,"can_execute_trades":False,
        }
    except (TypeError,ValueError,KeyError,OverflowError,IndexError,np.linalg.LinAlgError) as e:
        return unavailable(str(e),source)


def from_frozen_v10_snapshot(ticker,scores,snapshot_path,*,today=None):
    """Read-only exact-date monthly V10 observation; NEVER extrapolate daily."""
    source="frozen_v10_recovery_monthly"
    try:
        from research.v10_forward import read_verified, PROTOCOL_VERSION, FEATURES, WINDOW_MONTHS, ALPHA
        asof=_asof(scores,today)
        path=Path(snapshot_path)
        if not path.is_file():
            raise ValueError("No published frozen V10 snapshot")
        snapshot=read_verified(path)
        if snapshot.get("protocol_version")!=PROTOCOL_VERSION or snapshot.get("status")!="FROZEN_FORWARD_OBSERVATION":
            raise ValueError("Invalid frozen V10 protocol/status")
        if snapshot.get("signal_version")!=signals.SIGNAL_VERSION:
            raise ValueError("Frozen V10 signal version differs")
        if snapshot.get("label_horizon_sessions")!=HORIZON:
            raise ValueError("Frozen V10 forecast horizon differs")
        if snapshot.get("model")!="recovery_ridge_rolling60" or snapshot.get("alpha")!=ALPHA or snapshot.get("training_window_months")!=WINDOW_MONTHS:
            raise ValueError("Unexpected V10 model provenance")
        if snapshot.get("signal_date")!=str(asof):
            raise ValueError("Monthly V10 observation is not from the current adjusted-close session")
        if snapshot.get("universe_size")!=107:
            raise ValueError("Unexpected frozen V10 universe")
        params=snapshot.get("coefficients") or {}
        if params.get("feature_names")!=list(FEATURES):
            raise ValueError("Unexpected V10 feature coefficients")
        rows=snapshot.get("rows")
        if not isinstance(rows,list) or len(rows)<10:
            raise ValueError("Incomplete frozen V10 snapshot")
        if len({r["ticker"] for r in rows})!=len(rows):
            raise ValueError("Duplicate snapshot symbols")
        found=[r for r in rows if r["ticker"]==ticker.upper()]
        if len(found)!=1:
            raise ValueError("Ticker was not eligible in the frozen V10 universe at this month end")
        row=found[0]
        predicted=float(row["predicted_excess_21d"])
        if not isfinite(predicted):
            raise ValueError("Non-finite V10 forecast")
        return {
            "version":VERSION,"source":source,"status":"EXPERIMENTAL_PREDICTIVE_RESEARCH",
            "candidate":_candidate(predicted),"asof":str(asof),
            "horizon_sessions":HORIZON,
            "predicted_excess_21d":{"recovery_v10":predicted},
            "reasons":["Read directly from an immutable, hash-verified V10 monthly observation.",
                       "Monthly point-in-time model output, not a recalculated live/daily forecast.",
                       "±2pp research labels are unvalidated for this V10 model; no cross-model consensus implied."],
            "validated":False,"can_execute_trades":False,
        }
    except (OSError,TypeError,ValueError,KeyError,OverflowError,IndexError) as e:
        return unavailable(str(e),source)
