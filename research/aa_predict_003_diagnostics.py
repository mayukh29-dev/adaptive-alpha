"""AA-PREDICT-003: fixed, read-only diagnostic of AA-PREDICT-002 monthly outputs.

Tests month-by-month consistency, concentration, regime variation, and paired
ranking vs original baselines. No selection tuning, model refitting, or release
approval. 2021-2026 was previously consulted; exploratory only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXPERIMENT="AA-PREDICT-003"
ARMS=("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge",
      "v2_hybrid_direction","v2_hybrid_rank")
LABEL_BUY="BUY CANDIDATE"
LABEL_AVOID="AVOID CANDIDATE"


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as handle:
        for block in iter(lambda:handle.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def read_report(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("experiment_id")!="AA-PREDICT-002" or data.get("evidence_class")!="DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED":
        raise ValueError("Requires original development-only AA-PREDICT-002 JSON")
    if data.get("decision_authorized") is not False:
        raise ValueError("Unrecognized authorization state")
    monthly=data.get("monthly")
    if not isinstance(monthly,dict) or not set(ARMS).issubset(monthly):
        raise ValueError("Missing monthly per-arm observations: pass FULL JSON, not console summary")
    reference=None
    for name in ARMS:
        rows=monthly[name]
        if not isinstance(rows,list) or len(rows)<6:
            raise ValueError(f"{name}: insufficient monthly records")
        dates=[r["signal_date"] for r in rows]
        if dates!=sorted(set(dates)):
            raise ValueError(f"{name}: duplicate/unsorted dates")
        if reference is None:reference=dates
        elif dates!=reference:raise ValueError("Unmatched historical months across arms")
        for r in rows:
            if r.get("stocks",0)<10 or not isinstance(r.get("classification_counts"),dict):
                raise ValueError("Incomplete audit row")
            if sum(r["classification_counts"].values())!=r["stocks"]:
                raise ValueError("Classifications do not reconcile with stock count")
            if r.get("train_last_maturity_date","9999-99-99")>r["signal_date"]:
                raise ValueError("Training used future labels")
            for field in ("rank_ic","top_bottom_spread_pp"):
                x=r.get(field)
                if x is not None and not np.isfinite(float(x)):
                    raise ValueError("Nonfinite monthly statistic")
    return data


def mean(x):
    return float(np.mean(x)) if len(x) else None


def block_band(values,seed=2026,length=3,n=2000):
    a=np.array(values,dtype=float)
    if len(a)<6 or length>len(a):return None
    rng=np.random.default_rng(seed)
    samples=[]
    blocks=int(np.ceil(len(a)/length))
    for _ in range(n):
        starts=rng.integers(0,len(a),size=blocks)
        chosen=np.concatenate([(start+np.arange(length))%len(a) for start in starts])[:len(a)]
        samples.append(float(a[chosen].mean()))
    return [float(x) for x in np.quantile(samples,[.025,.975])]


def stability(rows,stat):
    observations=[(r["signal_date"],float(r[stat])) for r in rows if r.get(stat) is not None]
    if len(observations)<6:
        return {"n":len(observations),"status":"TOO_FEW_MONTHS"}
    values=np.array([v for _,v in observations])
    order=sorted(observations,key=lambda p:abs(p[1]),reverse=True)
    trim_n=max(1,int(len(values)*.1))
    excluded={d for d,_ in order[:trim_n]}
    retained=[v for d,v in observations if d not in excluded]
    half=len(values)//2
    return {
        "n":len(values),
        "mean":float(values.mean()),
        "median":float(np.median(values)),
        "positive_month_fraction":float((values>0).mean()),
        "early_half_mean":float(values[:half].mean()),
        "later_half_mean":float(values[half:].mean()),
        "three_month_block_bootstrap_exploratory_95pct":block_band(values),
        "mean_after_removing_largest_absolute_10pct_months":mean(retained),
        "excluded_count":trim_n,
        "largest_absolute_months":[{"signal_date":d,"value":v} for d,v in order[:5]],
    }


def group_spread(rows):
    matched=[]
    for r in rows:
        buy=r[LABEL_BUY];avoid=r[LABEL_AVOID]
        if int(buy["n"])>0 and int(avoid["n"])>0:
            if buy["mean_excess_pp"] is None or avoid["mean_excess_pp"] is None:
                raise ValueError("Selected group returns missing")
            matched.append((r["signal_date"],float(buy["mean_excess_pp"])-float(avoid["mean_excess_pp"])))
    if len(matched)<6:return {"status":"TOO_FEW_MATCHED_BUY_AVOID_MONTHS","matched_months":len(matched)}
    dates={d for d,_ in matched}
    chosen=[{"signal_date":d,"spread_pp":v} for d,v in matched]
    asrows=[{"signal_date":d,"spread":v} for d,v in matched]
    result=stability(asrows,"spread")
    result["matched_months"]=len(matched)
    result["months_without_both_classes"]=len(rows)-len(matched)
    return result


def paired(rows_a,rows_b,metric):
    a={r["signal_date"]:r.get(metric) for r in rows_a}
    b={r["signal_date"]:r.get(metric) for r in rows_b}
    dates=sorted(set(a)&set(b))
    vals=[float(a[d])-float(b[d]) for d in dates
          if a[d] is not None and b[d] is not None]
    return {
        "compared_metric":metric,"matched_months":len(vals),
        "mean_a_minus_b":mean(vals),
        "positive_month_fraction":float(np.mean(np.array(vals)>0)) if vals else None,
        "exploratory_block_band":block_band(vals),
    }


def spy_regimes(prices, dates):
    if not isinstance(prices.index,pd.DatetimeIndex) or prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Invalid benchmark calendar")
    if "SPY" not in prices:
        raise ValueError("SPY history required for optional regimes")
    regimes={}
    for d in dates:
        day=pd.Timestamp(d)
        if day not in prices.index:raise ValueError(f"Missing benchmark close for {d}")
        i=prices.index.get_loc(day)
        if i<63:
            regimes[d]="INSUFFICIENT_BENCHMARK_HISTORY"
            continue
        last,old=float(prices.at[day,"SPY"]),float(prices["SPY"].iloc[i-63])
        if not np.isfinite([last,old]).all() or min(last,old)<=0:
            raise ValueError(f"Bad benchmark observation for {d}")
        past63=last/old-1
        regimes[d]="UPTREND" if past63>=.05 else "DOWNTREND" if past63<=-.05 else "SIDEWAYS"
    return regimes


def apply_regimes(monthly,regimes):
    outcome={}
    for arm,rows in monthly.items():
        out={}
        for regime in ("UPTREND","SIDEWAYS","DOWNTREND"):
            selected=[r for r in rows if regimes.get(r["signal_date"])==regime]
            spread=[float(r["top_bottom_spread_pp"]) for r in selected if r["top_bottom_spread_pp"] is not None]
            ic=[float(r["rank_ic"]) for r in selected if r["rank_ic"] is not None]
            out[regime]={
                "months":len(selected),
                "mean_monthly_rank_ic":mean(ic),
                "mean_monthly_top_bottom_spread_pp":mean(spread),
                "positive_spread_month_fraction":float(np.mean(np.array(spread)>0)) if spread else None,
                "warning":"Small conditional samples and 2021+ consultation prevent inferential claims",
            }
        outcome[arm]=out
    return outcome


def run(validation,test,regime_prices=None):
    va=read_report(validation);te=read_report(test)
    if va.get("split")!="validation" or te.get("split")!="test":
        raise ValueError("Both expected split reports are required")
    dates_va=set(r["signal_date"] for r in va["monthly"][ARMS[0]])
    dates_te=set(r["signal_date"] for r in te["monthly"][ARMS[0]])
    if dates_va & dates_te:raise ValueError("Validation/test date overlap")
    reports={"validation":va,"test":te}
    results={}
    for label,source in reports.items():
        month=source["monthly"]
        results[label]={
            "arms":{
                name:{
                    "rank_ic":stability(month[name],"rank_ic"),
                    "top_bottom_spread_pp":stability(month[name],"top_bottom_spread_pp"),
                    "buy_avoid_monthly_spread":group_spread(month[name]),
                } for name in ARMS},
            "paired_vs_v1_hybrid":{
                name:{
                    "rank_ic":paired(month[name],month["v1_hybrid_ridge"],"rank_ic"),
                    "top_bottom_spread_pp":paired(month[name],month["v1_hybrid_ridge"],"top_bottom_spread_pp"),
                } for name in ARMS if name!="v1_hybrid_ridge"},
        }
    regimes=None
    if regime_prices is not None:
        dates=sorted(dates_va|dates_te)
        labels=spy_regimes(regime_prices,dates)
        regimes={split:apply_regimes({k:source["monthly"][k] for k in ARMS},labels)
                 for split,source in reports.items()}
    return {
        "experiment_id":EXPERIMENT,
        "status":"EXPLORATORY_DIAGNOSTICS_ONLY",
        "sources":{"validation_sha256":file_hash(validation),"test_sha256":file_hash(test)},
        "regime_definition":"SPY trailing 63 sessions >= +5% UP, <= -5% DOWN; otherwise SIDEWAYS",
        "regimes":regimes,
        "results":results,
        "decision_authorized":False,
        "warnings":[
            "The test period has been repeatedly consulted and is NOT an untouched holdout",
            "Block bands are exploratory, do not correct for multiple model searches or universe bias",
            "Concentration is measured on monthly averages, not independently attributed stock returns",
            "Market regimes use only SPY information available as of signal dates",
            "No prediction refitting, parameter tuning, deployable portfolio returns or calibrated trading costs",
            "Rank scores and raw logistic probabilities are not calibrated expected returns",
        ],
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation",required=True)
    parser.add_argument("--test",required=True)
    parser.add_argument("--history",default=None,help="Optional local history folder for SPY regime audit")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    history=None
    if args.history:
        import backtest_v82 as bt
        history=bt.load_prices(args.history,["SPY"])
    report=run(args.validation,args.test,regime_prices=history)
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as fp:json.dump(report,fp,indent=2,allow_nan=False)
    print(json.dumps({
        "status":report["status"],"output":str(path),
        "diagnostics":{
            split:{arm:{
                "rank_ic_positive_fraction":data["rank_ic"].get("positive_month_fraction"),
                "spread_positive_fraction":data["top_bottom_spread_pp"].get("positive_month_fraction"),
                "mean_spread_after_top_10pct_removal":data["top_bottom_spread_pp"].get("mean_after_removing_largest_absolute_10pct_months"),
                "buy_avoid_months":data["buy_avoid_monthly_spread"].get("matched_months"),
            } for arm,data in value["arms"].items()}
            for split,value in report["results"].items()},
        "regimes":report["regimes"],
        "decision_authorized":False,
    },indent=2,allow_nan=False))


if __name__=="__main__":
    main()
