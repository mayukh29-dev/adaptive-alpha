"""AA-TREND-001: held-forward directional diagnostics, no strategy modifications.

Audits frozen V10 21-session snapshots with their matured outcomes. Strictly
requires original hash-linked records; never backfills missing predictions.
No forward data? Report NOT_ENOUGH_FORWARD_EVIDENCE rather than invent accuracy.
No Buy/Hold/Sell recommendations, model fitting, or mutation of the ledger.
Additional 5/63 session horizons require newly pre-registered predictions,
which are NOT reconstructed from the 21-session frozen snapshot.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

try:
    from .v10_forward import read_verified
except ImportError:
    from v10_forward import read_verified

PROTOCOL="AA-TREND-001"
TARGET_HORIZON=21
THRESHOLD=0.0


def evaluate(ledger, *, min_dates=12):
    ledger=Path(ledger)
    snaps=ledger/"snapshots"
    outcomes=ledger/"outcomes"
    results=[]
    for path in sorted(outcomes.glob("*.json")):
        outcome=read_verified(path)
        date=outcome.get("signal_date")
        original=read_verified(snaps/f"{date}.json")
        if outcome.get("source_snapshot_hash")!=original.get("record_hash"):
            raise ValueError(f"Snapshot hash mismatch for {date}")
        if outcome.get("protocol_version")!=original.get("protocol_version"):
            raise ValueError("Protocol mismatch")
        if original.get("label_horizon_sessions")!=TARGET_HORIZON:
            raise ValueError("Unexpected forecast horizon")
        if outcome.get("status")!="MATURED_OBSERVATION" or original.get("status")!="FROZEN_FORWARD_OBSERVATION":
            raise ValueError("Invalid forward record status")
        predicted=original.get("rows")
        actual=outcome.get("rows")
        if not isinstance(predicted,list) or not isinstance(actual,list) or len(predicted)<10 or len(actual)!=len(predicted):
            raise ValueError("Incomplete outcome records")
        p={r["ticker"]:r for r in predicted}
        a={r["ticker"]:r for r in actual}
        if len(p)!=len(predicted) or len(a)!=len(actual) or set(p)!=set(a):
            raise ValueError("Mismatched or duplicate tickers")
        prediction=np.array([float(p[t]["predicted_excess_21d"]) for t in sorted(p)])
        realized=np.array([float(a[t]["realized_excess_21d"]) for t in sorted(p)])
        if not np.isfinite(prediction).all() or not np.isfinite(realized).all():
            raise ValueError("Nonfinite predictions/outcomes")
        # Clear directional target is outperform/underperform SPY, not stock
        # absolute price direction. Flat exactly zero is excluded from binary
        # accuracy and counted explicitly.
        nonzero=realized!=0
        valid=int(nonzero.sum())
        if valid<10:raise ValueError("Insufficient nonzero labels")
        directional=float(np.mean((prediction[nonzero]>THRESHOLD)==(realized[nonzero]>0)))
        always_positive=float(np.mean(realized[nonzero]>0))
        always_negative=1-always_positive
        majority=max(always_positive,always_negative)
        results.append({
            "signal_date":date,
            "maturity_date":outcome.get("maturity_date"),
            "n_tickers":len(p),
            "nonzero_labels":valid,
            "zero_labels":len(p)-valid,
            "directional_accuracy":directional,
            "always_positive_accuracy":always_positive,
            "always_negative_accuracy":always_negative,
            "majority_baseline_accuracy":majority,
            "mean_abs_prediction_error_pp":float(np.mean(np.abs(prediction-realized))*100),
            "zero_excess_forecast_mae_pp":float(np.mean(np.abs(realized))*100),
        })
    if len({x["signal_date"] for x in results})!=len(results):
        raise ValueError("Duplicate signal dates")
    enough=len(results)>=min_dates
    return {
        "protocol":PROTOCOL,
        "status":"EXPLORATORY_FORWARD_METRICS" if enough else "NOT_ENOUGH_FORWARD_EVIDENCE",
        "decision_authorized":False,
        "horizon_sessions":TARGET_HORIZON,
        "matured_signal_dates":len(results),
        "required_signal_dates":min_dates,
        "objective":"Predict sign of 21-session stock excess return vs SPY",
        "summary":({
            "mean_monthly_directional_accuracy":float(np.mean([x["directional_accuracy"] for x in results])),
            "mean_monthly_majority_baseline_accuracy":float(np.mean([x["majority_baseline_accuracy"] for x in results])),
            "mean_monthly_model_mae_pp":float(np.mean([x["mean_abs_prediction_error_pp"] for x in results])),
            "mean_monthly_zero_forecast_mae_pp":float(np.mean([x["zero_excess_forecast_mae_pp"] for x in results])),
        } if results else None),
        "months":results,
        "warnings":[
            "Multiple stocks in one signal month are correlated; do not treat them as independent trials",
            "Majority baseline uses realized labels and is a diagnostic upper-bound style reference, not tradable forecasting",
            "Monthly directional accuracy and excess-return MAE do not establish economic value",
            "The 5- and 63-session horizons require newly recorded predictions and independent maturation",
            "Historical retrospective universe and vendor adjusted prices require independent audits",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ledger",default="v10_forward_ledger")
    p.add_argument("--min-dates",type=int,default=12)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    if args.min_dates<1: p.error("--min-dates must be positive")
    result=evaluate(args.ledger,min_dates=args.min_dates)
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
    print(json.dumps({"status":result["status"],
                      "matured_signal_dates":result["matured_signal_dates"],
                      "summary":result["summary"],
                      "output":str(target)},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
