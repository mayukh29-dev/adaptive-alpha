"""AA-QMR-001: strict six-arm matched comparison audit, no model refitting.

Runs from historical walk-forward CSVs produced by V10. Baselines are
untouched artifacts, not new estimates. New challenger data must come from
separately audited point-in-time fundamentals and cannot be fabricated here.

This program only verifies and compares PRE-EXISTING paper return records.
It never writes to the frozen V10 results or offers Buy/Hold/Sell ratings.
The previously inspected 2023+ period is DEVELOPMENT evidence, not untouched
out-of-sample evidence. An independent prospective evaluation is still needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ID="AA-QMR-001"
ARMS={
    "original_momentum":"momentum_monthly.csv",
    "original_recovery_v10":"recovery_monthly.csv",
    "original_hybrid":"hybrid_monthly.csv",
    "quality_momentum":"quality_momentum_monthly.csv",
    "quality_recovery":"quality_recovery_monthly.csv",
    "adaptive_ensemble":"adaptive_ensemble_monthly.csv",
}
BASELINES=tuple(list(ARMS)[:3])
CHALLENGERS=tuple(list(ARMS)[3:])
WEIGHTS={"quality":0.26,"momentum":0.26,"recovery":0.22,"risk":0.26}
REQUIRED_COLUMNS={"signal_date","next_date","strategy_return","turnover","spy_return"}
RETROSPECTIVE_STATUS="DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED"


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def load_arm(path,source_cost_bps,target_cost_bps,expected_split):
    path=Path(path)
    df=pd.read_csv(path)
    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(REQUIRED_COLUMNS-set(df))}")
    if "split" not in df:
        raise ValueError(f"{path}: missing historical split label")
    if set(df.split.dropna())-{"training","validation","test"}:
        raise ValueError(f"{path}: unknown split")
    frame=df.loc[df.split==expected_split].copy()
    if frame.empty:
        raise ValueError(f"{path}: no rows for split {expected_split}")
    for c in ("signal_date","next_date"):
        frame[c]=pd.to_datetime(frame[c],format="%Y-%m-%d",errors="raise")
        if frame[c].isna().any(): raise ValueError(f"Missing {c}")
    if frame.signal_date.duplicated().any() or not frame.signal_date.is_monotonic_increasing:
        raise ValueError(f"{path}: duplicate or unsorted signal dates")
    if (frame.next_date<=frame.signal_date).any():
        raise ValueError(f"{path}: invalid rebalance window")
    for c in ("strategy_return","turnover","spy_return"):
        frame[c]=pd.to_numeric(frame[c],errors="raise")
        if not np.isfinite(frame[c]).all(): raise ValueError(f"{path}: invalid {c}")
    if (frame.turnover<0).any() or (frame.strategy_return<=-1).any():
        raise ValueError(f"{path}: invalid turnover or bankrupt return")
    if not (math.isfinite(source_cost_bps) and math.isfinite(target_cost_bps)
            and source_cost_bps>=0 and target_cost_bps>=0):
        raise ValueError("Invalid transaction costs")
    # Existing V10 monthly returns are net of recorded source costs.
    frame["net_comparable"]=frame.strategy_return-(
        frame.turnover*(target_cost_bps-source_cost_bps)/10000)
    if (frame.net_comparable<=-1).any():
        raise ValueError("Adjusted strategy return below -100%")
    return frame.reset_index(drop=True)


def ensure_aligned(arms):
    if not arms:raise ValueError("No arm data")
    reference=None
    spy_reference=None
    for name,df in arms.items():
        periods=list(zip(df.signal_date,df.next_date))
        spy=df.spy_return.to_numpy(dtype=float)
        if reference is None:
            reference=periods
            spy_reference=spy
        elif periods!=reference or not np.allclose(spy,spy_reference,rtol=0,atol=1e-12):
            raise ValueError(f"Unmatched periods or SPY observations for {name}")
    return reference


def metrics(frame):
    returns=frame.net_comparable.to_numpy(dtype=float)
    spy=frame.spy_return.to_numpy(dtype=float)
    years=(frame.next_date.iloc[-1]-frame.signal_date.iloc[0]).days/365.25
    if years<=0:raise ValueError("Invalid time span")
    growth=np.cumprod(1+returns)
    drawdown=np.r_[1,growth]/np.maximum.accumulate(np.r_[1,growth])-1
    cagr=(growth[-1]**(1/years)-1)*100
    benchmark=np.prod(1+spy)
    if np.any(spy<=-1):raise ValueError("Invalid benchmark")
    n=len(returns)
    difference=returns-spy
    active_error=float(np.std(difference,ddof=1)) if n>1 else None
    return {
        "months":n,
        "cagr_pct":float(cagr),
        "spy_cagr_pct":float((benchmark**(1/years)-1)*100),
        "max_drawdown_pct":float(drawdown.min()*100),
        "mean_monthly_excess_pp":float(difference.mean()*100),
        "active_vol_monthly_pp":(float(active_error*100) if active_error is not None else None),
        "turnover_sum":float(frame.turnover.sum()),
        "positive_excess_month_fraction":float((difference>0).mean()),
    }


def run(source,split="test",target_cost_bps=25.0,allow_challengers=False):
    source=Path(source)
    evaluation_path=source/"evaluation.json"
    if not evaluation_path.is_file():
        raise FileNotFoundError("Require V10 evaluation.json to verify original cost settings")
    ev=json.loads(evaluation_path.read_text(encoding="utf-8"))
    orig=ev.get("cost_bps")
    if type(orig) not in (float,int) or not math.isfinite(orig) or orig<0:
        raise ValueError("evaluation.json cost_bps missing or invalid")
    # Candidate CSVs are not accepted by default; comparing fabricated or
    # retrospectively synthesized factor scores would create false confidence.
    chosen=BASELINES+CHALLENGERS if allow_challengers else BASELINES
    if allow_challengers:
        raise ValueError("Challenger ingestion remains blocked until a separate, "
                         "audited point-in-time fundamentals provenance contract is approved")
    frames={}
    file_hashes={}
    for name in chosen:
        path=source/ARMS[name]
        frames[name]=load_arm(path,float(orig),target_cost_bps,split)
        file_hashes[name]=digest(path)
    ensure_aligned(frames)
    return {
        "experiment_id":ID,
        "evidence_class":RETROSPECTIVE_STATUS,
        "frozen_v10_modified":False,
        "split":split,
        "source_cost_bps":float(orig),
        "comparison_cost_bps":float(target_cost_bps),
        "priorities":WEIGHTS,
        "source_evaluation_sha256":digest(evaluation_path),
        "baseline_file_sha256":file_hashes,
        "baseline_metrics":{name:metrics(frame) for name,frame in frames.items()},
        "challengers":{name:{"status":"BLOCKED_MISSING_POINT_IN_TIME_PROVENANCE"}
                       for name in CHALLENGERS},
        "live_authorization":False,
        "limitations":[
            "2023+ historical test was previously consulted; development evidence only",
            "Historical universe and sectors retrospectively selected",
            "Vendor corporate actions and adjusted prices require independent audit",
            "Cost change is a simple turnover repricing, not a market microstructure simulation",
            "Realistic next-session fills, spreads, liquidity and slippage not established",
            "Frozen V10 forward paper snapshots are separate and unchanged",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,help="Existing V10 rolling-60 results directory")
    p.add_argument("--split",choices=("validation","test"),default="test")
    p.add_argument("--cost-bps",type=float,default=25.0)
    p.add_argument("--output",default="aa_qmr_001_baselines.json")
    args=p.parse_args()
    result=run(args.source,args.split,args.cost_bps)
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({"status":"BASELINE_COMPARISON_ONLY","output":str(path),
                      "baseline_metrics":result["baseline_metrics"],
                      "challengers":"BLOCKED_PENDING_PIT_DATA"},indent=2))
if __name__=="__main__":
    main()
