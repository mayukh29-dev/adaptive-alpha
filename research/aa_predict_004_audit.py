"""AA-PREDICT-004 — as-of stock-level decision reliability & portfolio audit.

Replays the *unchanged* AA-PREDICT-002 models on local historical price
panels, produces stock-level predictions for five predefined arms and a
strict Ranking + Direction agreement policy. Sector audit, equal-weight
long-only BUY baskets, next-close entry, overlapping 21-session labels
and monthly nonoverlapping next-close to next-close paper returns are
reported separately. Retrospective universe / sector labels, consulted
2021-2026 data, no point-in-time fundamentals or execution-quality fills.

DO NOT treat retrospective exploratory results as actionable advice.
Frozen V10 and public decision engine remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import aa_predict_002 as old
except ImportError:
    import aa_predict_002 as old

ID = "AA-PREDICT-004"
ARMS = ("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge",
        "v2_hybrid_direction","v2_hybrid_rank","ranking_direction_agreement")
BUY, HOLD, AVOID = old.LABELS
COST_BPS = 25.
HORIZON=old.H
SPLITS=old.SPLITS


def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_prices(prices):
    if (not isinstance(prices.index,pd.DatetimeIndex) or prices.index.tz is not None
        or prices.index.has_duplicates or not prices.index.is_monotonic_increasing
        or prices.columns.duplicated().any() or "SPY" not in prices):
        raise ValueError("Require a unique, sorted exchange-local market panel with SPY")


def agreement(rank_labels,direction_labels):
    """Directional only for two matching models; otherwise abstain."""
    if len(rank_labels)!=len(direction_labels):
        raise ValueError("Unmatched model prediction arrays")
    return np.array([a if a==b and a!=HOLD else HOLD
                     for a,b in zip(rank_labels,direction_labels)],dtype=object)


def prediction_records(rows,prices,sectors,*,split,train_months=old.TRAIN_MONTHS,
                       min_months=old.MIN_MONTHS):
    """Train only on already matured labels; preserve exact v2 objectives."""
    _guard_prices(prices)
    if split not in SPLITS:raise ValueError("Unknown split")
    first,last=SPLITS[split]
    dates=sorted({r["signal_date"] for r in rows})
    output=[]
    for date in dates:
        if str(date.date())<first or last and str(date.date())>last:continue
        current=[r for r in rows if r["signal_date"]==date]
        past=[r for r in rows if r["signal_date"]<date and r["maturity_date"]<=date]
        mature=sorted({r["signal_date"] for r in past})
        if len(mature)<min_months:continue
        selected=set(mature[-train_months:])
        past=[r for r in past if r["signal_date"] in selected]
        if not past or max(r["maturity_date"] for r in past)>date:
            raise ValueError("Training label maturity violation")
        which={name:old.train_and_predict(name,past,current) for name in ARMS[:-1]}
        labels={name:old.labels_for(name,preds) for name,preds in which.items()}
        labels["ranking_direction_agreement"]=agreement(
            labels["v2_hybrid_rank"],labels["v2_hybrid_direction"])
        location=prices.index.get_loc(date)
        if location+HORIZON>=len(prices) or location+1>=len(prices):
            raise ValueError("Missing complete forward 21-session window")
        maturity=prices.index[location+HORIZON]
        entry=prices.index[location+1]
        # Distinct benchmark horizons: signals to maturity vs executable
        # illustrative next-session-close to maturity.
        b0=float(prices.at[date,"SPY"])
        be=float(prices.at[entry,"SPY"])
        bm=float(prices.at[maturity,"SPY"])
        if not np.isfinite([b0,be,bm]).all() or min(b0,be,bm)<=0:
            raise ValueError("Missing benchmark execution/maturity prices")
        for i,r in enumerate(current):
            ticker=r["ticker"]
            if ticker not in sectors:raise ValueError("Missing sector for signal-eligible ticker")
            p0=float(prices.at[date,ticker])
            pe=float(prices.at[entry,ticker])
            pm=float(prices.at[maturity,ticker])
            if not np.isfinite([p0,pe,pm]).all() or min(p0,pe,pm)<=0:
                raise ValueError(f"{ticker} {date.date()}: missing later close; audit delisting")
            true_excess=float(pm/p0-bm/b0)
            if not np.isclose(true_excess,r["actual"],atol=1e-10):
                raise ValueError("AA-002 label or source price mismatch")
            base={"signal_date":str(date.date()),"entry_date":str(entry.date()),
                  "maturity_date":str(maturity.date()),"ticker":ticker,
                  "sector":sectors[ticker],"actual_excess_21d":true_excess,
                  "next_close_to_maturity_stock_return":float(pm/pe-1),
                  "next_close_to_maturity_spy_return":float(bm/be-1),
                  "train_last_maturity_date":str(max(q["maturity_date"] for q in past).date())}
            for arm in ARMS:
                score=None if arm=="ranking_direction_agreement" else float(which[arm][i])
                output.append({**base,"arm":arm,"model_output":score,
                               "candidate":str(labels[arm][i])})
    if not output:raise ValueError("No mature monthly forecast records for requested split")
    return output


def selection_metrics(records):
    """Stock-level independent of portfolio: mixed-month and sector audits."""
    per_arm={}
    for arm in ARMS:
        data=[r for r in records if r["arm"]==arm]
        if not data:raise ValueError(f"No records for {arm}")
        if any(r["candidate"] not in old.LABELS for r in data):
            raise ValueError("Invalid classification")
        counts=Counter(r["candidate"] for r in data)
        groups={}
        for label in old.LABELS:
            x=[r for r in data if r["candidate"]==label]
            truth=np.array([r["actual_excess_21d"] for r in x],dtype=float)
            groups[label]={
                "stock_months":len(x),
                "mean_excess_pp":float(truth.mean()*100) if len(x) else None,
                "median_excess_pp":float(np.median(truth)*100) if len(x) else None,
                "fraction_above_spy":float(np.mean(truth>0)) if len(x) else None,
                "correct_direction_fraction":float(np.mean(truth>0)) if label==BUY and len(x) else
                     float(np.mean(truth<0)) if label==AVOID and len(x) else None,
            }
        months=sorted({r["signal_date"] for r in data})
        per_month=[]
        sectors={}
        for m in months:
            observed=[r for r in data if r["signal_date"]==m]
            a=[r["actual_excess_21d"] for r in observed if r["candidate"]==BUY]
            b=[r["actual_excess_21d"] for r in observed if r["candidate"]==AVOID]
            per_month.append({
                "signal_date":m,
                "buy_count":len(a),"avoid_count":len(b),
                "buy_minus_avoid_pp":float(100*(np.mean(a)-np.mean(b))) if a and b else None,
            })
        for sector in sorted({r["sector"] for r in data}):
            xs=[r for r in data if r["sector"]==sector]
            purchases=[r["actual_excess_21d"] for r in xs if r["candidate"]==BUY]
            avoids=[r["actual_excess_21d"] for r in xs if r["candidate"]==AVOID]
            sectors[sector]={
                "stock_months":len(xs),
                "buy_count":len(purchases),
                "avoid_count":len(avoids),
                "buy_mean_excess_pp":float(100*np.mean(purchases)) if purchases else None,
                "avoid_mean_excess_pp":float(100*np.mean(avoids)) if avoids else None,
            }
        matched=[r["buy_minus_avoid_pp"] for r in per_month
                 if r["buy_minus_avoid_pp"] is not None]
        sector_buy_count=sum(v["buy_count"] for v in sectors.values())
        per_arm[arm]={
            "stock_months":len(data),"months":len(months),
            "coverage_fraction":float((counts[BUY]+counts[AVOID])/len(data)),
            "classification_counts":dict(counts),"groups":groups,
            "matched_buy_avoid_months":len(matched),
            "mean_monthly_buy_minus_avoid_pp":float(np.mean(matched)) if matched else None,
            "positive_buy_minus_avoid_month_fraction":float(np.mean(np.array(matched)>0)) if matched else None,
            "sector_buy_count_share":{s:v["buy_count"]/sector_buy_count if sector_buy_count else 0
                                     for s,v in sectors.items()},
            "sector_breakdown":sectors,
            "month_level":per_month,
        }
    return per_arm


def paper_baskets(records,prices,*,cost_bps=COST_BPS):
    """Nonoverlapping next monthly entry-close to next entry-close BUY baskets.

    Rebalances ONLY on the next session after each signal, uses signal-date
    selections, carries cash at 0% when none. Bid/ask/market impact/dividends,
    borrowing, tax, and delistings not independently audited. Stock returns
    in this path are distinct from 21-session signal diagnostic labels.
    """
    if cost_bps<0 or not np.isfinite(cost_bps):
        raise ValueError("Cost must be finite and nonnegative")
    _guard_prices(prices)
    months=sorted({r["signal_date"] for r in records})
    records_by={(a,m):[r for r in records if r["arm"]==a and r["signal_date"]==m]
                for a in ARMS for m in months}
    out={}
    for arm in ARMS:
        previous={}
        equity=1.;peak=1.
        benchmark=1.
        monthly=[]
        for j in range(len(months)-1):
            when=months[j]
            current=records_by[(arm,when)]
            following=records_by[(arm,months[j+1])]
            if not current or not following:raise ValueError("Missing complete comparison month")
            start=pd.Timestamp(current[0]["entry_date"])
            end=pd.Timestamp(following[0]["entry_date"])
            if end<=start or start not in prices.index or end not in prices.index:
                raise ValueError("Invalid monthly next-close entry schedule")
            selected=sorted(r["ticker"] for r in current if r["candidate"]==BUY)
            if len(selected)!=len(set(selected)):raise ValueError("Duplicate purchases")
            weights={t:1/len(selected) for t in selected}
            turnover=sum(abs(weights.get(t,0)-previous.get(t,0)) for t in set(weights)|set(previous))
            raw=0.
            for ticker,weight in weights.items():
                x=float(prices.at[start,ticker])
                y=float(prices.at[end,ticker])
                if not np.isfinite([x,y]).all() or min(x,y)<=0:
                    raise ValueError(f"{ticker}: missing execution period prices; audit")
                raw+=weight*(y/x-1)
            b0=float(prices.at[start,"SPY"]);b1=float(prices.at[end,"SPY"])
            if not np.isfinite([b0,b1]).all() or min(b0,b1)<=0:
                raise ValueError("Missing monthly benchmark price")
            net=raw-turnover*cost_bps/10000
            if net<=-1:raise ValueError("Invalid net paper period return")
            equity*=1+net
            benchmark*=b1/b0
            peak=max(peak,equity)
            monthly.append({"signal_date":when,"entry_date":str(start.date()),
                            "exit_date":str(end.date()),"buy_count":len(selected),
                            "turnover":turnover,
                            "gross_return":raw,"cost_deduction":turnover*cost_bps/10000,
                            "net_return":net,"spy_return":b1/b0-1,
                            "equity":equity,"spy_equity":benchmark})
            previous=weights
        if len(monthly)<2:raise ValueError("Insufficient complete nonoverlapping paper months")
        path=np.array([1.]+[r["equity"] for r in monthly])
        spy_path=np.array([1.]+[r["spy_equity"] for r in monthly])
        dd=path/np.maximum.accumulate(path)-1
        time=(pd.Timestamp(monthly[-1]["exit_date"])-pd.Timestamp(monthly[0]["entry_date"])).days/365.25
        if time<=0:raise ValueError("Nonpositive portfolio time")
        out[arm]={
            "periods":len(monthly),
            "first_entry":monthly[0]["entry_date"],
            "last_exit":monthly[-1]["exit_date"],
            "total_return_pct":float((path[-1]-1)*100),
            "cagr_pct":float((path[-1]**(1/time)-1)*100),
            "max_drawdown_pct":float(dd.min()*100),
            "spy_total_return_pct":float((spy_path[-1]-1)*100),
            "spy_cagr_pct":float((spy_path[-1]**(1/time)-1)*100),
            "cash_months":sum(r["buy_count"]==0 for r in monthly),
            "average_buy_count":float(np.mean([r["buy_count"] for r in monthly])),
            "sum_absolute_turnover":float(sum(r["turnover"] for r in monthly)),
            "cost_bps_per_unit_turnover":float(cost_bps),
            "monthly":monthly,
        }
    return out


def compare(rows,prices,sectors,*,split="validation",cost_bps=COST_BPS):
    stock=prediction_records(rows,prices,sectors,split=split)
    return {
        "experiment_id":ID,
        "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
        "split":split,
        "decision_authorized":False,
        "training_min_months":old.MIN_MONTHS,
        "training_window_months":old.TRAIN_MONTHS,
        "candidate_policy":"Ranking and Direction must both call the same BUY/AVOID; else HOLD",
        "signal_quality":selection_metrics(stock),
        "nonoverlapping_monthly_paper_buy_baskets":paper_baskets(stock,prices,cost_bps=cost_bps),
        "model_predictions":stock,
        "warnings":[
            "Retrospective 107-stock universe and sectors are not point-in-time membership",
            "Both 2021-2022 and consulted 2023+ are development data, not independent validation",
            "New agreement rule selected after studying earlier results: exploratory only",
            "All model training labels matured by signal date; no model predictions refit on future labels",
            "21-session diagnostic outcomes and nonoverlapping next-close portfolio returns use different horizons",
            "Portfolio Buy selections are equal weighted, unhedged, and held for next monthly rebalancing",
            "Illustrative 25bps per unit turnover only: not real fills, taxes, spread, market impact, or execution",
            "No calibrated probabilities; rank is relative score; no literal SELL instruction",
            "No risk-adjusted, statistically proven edge or trading authorization",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--history",default="history")
    p.add_argument("--split",choices=tuple(SPLITS),default="validation")
    p.add_argument("--cost-bps",type=float,default=COST_BPS)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    import backtest_v82 as bt
    sectors={r["ticker"]:r["sector"] for r in bt.read_master(args.master)
             if r["ticker"] not in {"NWE","CHRD","NCMI"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Require the original 107-stock retrospective research universe")
    prices=bt.load_prices(args.history,["SPY"]+list(sectors))
    rows=old.make_rows(prices,old.build_features(prices))
    report=compare(rows,prices,sectors,split=args.split,cost_bps=args.cost_bps)
    report["source_master_sha256"]=hash_file(args.master)
    dest=Path(args.output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({
        "status":"DEVELOPMENT_RELIABILITY_AUDIT_ONLY",
        "output":str(dest),
        "experiment_id":ID,
        "split":args.split,
        "signal_summary":{a:{
            "coverage_fraction":v["coverage_fraction"],
            "mean_monthly_buy_minus_avoid_pp":v["mean_monthly_buy_minus_avoid_pp"],
            "positive_buy_minus_avoid_month_fraction":v["positive_buy_minus_avoid_month_fraction"],
            "matched_buy_avoid_months":v["matched_buy_avoid_months"],
        } for a,v in report["signal_quality"].items()},
        "paper_summary":{a:{k:v[k] for k in ("periods","cagr_pct",
            "max_drawdown_pct","spy_cagr_pct","cash_months","average_buy_count")}
                         for a,v in report["nonoverlapping_monthly_paper_buy_baskets"].items()},
        "decision_authorized":False,
    },indent=2,allow_nan=False))


if __name__=="__main__":
    main()
