"""AA-DECISION-001: exact v0.1 decision-policy historical monthly replay.

Development-only evaluation on local adjusted CLOSE files. No future data enters
decision_research.classify; labels are checked 21 exchange sessions after
signal and paper entries are measured from NEXT session close. Price-only
candidate groups are not implementable portfolios. No executed trades.

WARNING: local master universe/sector labels are retrospective; 2021+ and
2023+ have already been consulted. Not independent evidence of accuracy.
Never modify frozen V10 forecasts, original strategy CSVs, or forward ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import decision_research
import signals

EXPERIMENT="AA-DECISION-001"
SPLITS={"validation":("2021-01-01","2022-12-31"),
        "test":("2023-01-01",None)}
H=decision_research.HORIZON_SESSIONS
LABELS=("BUY CANDIDATE","HOLD / WATCH","AVOID CANDIDATE")
COST_BPS_DEFAULT=25.0


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda:fp.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def safe_mean(x):
    a=np.asarray(list(x),dtype=float)
    return float(a.mean()) if len(a) else None


def get_month_ends(index):
    """Last observed SPY date per calendar month; require full next month."""
    series=pd.Series(index,index=index)
    return list(series.groupby(index.to_period("M")).last())


def replay(prices, *, split="validation", cost_bps=COST_BPS_DEFAULT):
    if split not in SPLITS:
        raise ValueError("Unknown evaluation split")
    if not np.isfinite(cost_bps) or cost_bps<0:
        raise ValueError("Costs must be finite and nonnegative")
    if not isinstance(prices.index,pd.DatetimeIndex) or prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Daily exchange-session calendar must be sorted and unique")
    if "SPY" not in prices or len(prices.columns)<2:
        raise ValueError("Require SPY and at least one stock")
    if prices.columns.duplicated().any():
        raise ValueError("Duplicate ticker columns")
    if prices.index.tz is not None:
        raise ValueError("Use exchange-local daily naive close dates")
    begin,end=SPLITS[split]
    stocks=sorted(t for t in prices if t!="SPY")
    rows=[]
    monthly=[]
    for when in get_month_ends(prices.index):
        if str(when.date())<begin or (end and str(when.date())>end):
            continue
        loc=prices.index.get_loc(when)
        if loc+H>=len(prices):
            continue   # Incomplete horizon: never use partial outcomes.
        entry=prices.index[loc+1]
        maturity=prices.index[loc+H]
        spy0=float(prices.at[when,"SPY"])
        spy1=float(prices.at[maturity,"SPY"])
        spy_entry=float(prices.at[entry,"SPY"])
        if not all(np.isfinite([spy0,spy1,spy_entry])) or min(spy0,spy1,spy_entry)<=0:
            raise ValueError(f"SPY missing a required price on {when.date()}")
        monthrows=[]
        for ticker in stocks:
            value=prices.iloc[loc][ticker]
            if not np.isfinite(value) or value<=0:
                # Missing historical stock price is not a bearish signal.
                monthrows.append({"date":str(when.date()),"ticker":ticker,"classification":"INSUFFICIENT_EVIDENCE"})
                continue
            # Precisely 127 as-of closes are sufficient for latest_scores and
            # prevent future data from entering the rule's computation.
            first=max(0,loc-126)
            segment=prices.iloc[first:loc+1][[ticker]].rename(columns={ticker:"Close"})
            scores=signals.latest_scores(segment)
            decision=decision_research.classify(scores,today=when.date())
            label=decision["candidate"]
            if decision["status"]=="INSUFFICIENT_EVIDENCE":
                monthrows.append({"date":str(when.date()),"ticker":ticker,"classification":"INSUFFICIENT_EVIDENCE"})
                continue
            if label not in LABELS or decision["validated"] or decision["can_execute_trades"]:
                raise ValueError("Unexpected decision-engine state")
            p0=float(prices.at[when,ticker])
            p1=float(prices.at[maturity,ticker])
            pe=float(prices.at[entry,ticker])
            if not all(np.isfinite([p0,p1,pe])) or min(p0,p1,pe)<=0:
                raise ValueError(f"{ticker} eligible on {when.date()} but missing later price; audit delisting")
            # Quality of SIGNAL: 21-session stock-relative-to-SPY return.
            excess=(p1/p0-1)-(spy1/spy0-1)
            # Paper return illustration: buy at next close, exit at maturity
            # close, 25 bps round-trip reference friction for each stock.
            paper=(p1/pe-1)-cost_bps/10000
            spy_paper=spy1/spy_entry-1
            monthrows.append({
                "date":str(when.date()),"ticker":ticker,
                "classification":label,
                "excess_return_21":float(excess),
                "paper_return_net":float(paper),
                "spy_paper_return":float(spy_paper),
                "correct_direction":(bool(excess>0) if label=="BUY CANDIDATE"
                                      else bool(excess<0) if label=="AVOID CANDIDATE"
                                      else None),
            })
        rated=[r for r in monthrows if r["classification"] in LABELS]
        if rated:
            labels=Counter(r["classification"] for r in monthrows)
            group={}
            for label in LABELS:
                subset=[r for r in rated if r["classification"]==label]
                positive=[r for r in subset if r["excess_return_21"]>0]
                group[label]={
                    "n":len(subset),
                    "mean_excess_pp":safe_mean(r["excess_return_21"]*100 for r in subset),
                    "mean_next_close_net_paper_return_pct":safe_mean(r["paper_return_net"]*100 for r in subset),
                    "mean_matched_spy_paper_return_pct":safe_mean(r["spy_paper_return"]*100 for r in subset),
                    "positive_excess_fraction":len(positive)/len(subset) if subset else None,
                    "correct_direction_fraction":safe_mean(r["correct_direction"] for r in subset
                                                          if r["correct_direction"] is not None),
                }
            monthly.append({
                "signal_date":str(when.date()),"maturity_date":str(maturity.date()),
                "eligible":len(rated),"total_universe":len(stocks),
                "classifications":{label:labels[label] for label in LABELS},
                "insufficient_evidence":len(stocks)-len(rated),
                "groups":group,
            })
        rows.extend(monthrows)
    if not monthly:
        raise ValueError("No complete eligible signal months for this split")
    count=Counter(r["classification"] for r in rows)
    rated=[r for r in rows if r["classification"] in LABELS]
    out={}
    for label in LABELS:
        subset=[r for r in rated if r["classification"]==label]
        out[label]={
            "n":len(subset),
            "mean_21d_excess_pp":safe_mean(r["excess_return_21"]*100 for r in subset),
            "positive_excess_fraction":safe_mean(r["excess_return_21"]>0 for r in subset),
            "directional_hit_fraction":safe_mean(r["correct_direction"] for r in subset
                                                 if r["correct_direction"] is not None),
            "mean_next_close_net_paper_return_pct":safe_mean(r["paper_return_net"]*100 for r in subset),
            "mean_matched_spy_paper_return_pct":safe_mean(r["spy_paper_return"]*100 for r in subset),
        }
    # Equal-month averages preserve some visibility into monthly dependence;
    # this still isn't an independent statistical confidence statement.
    buy=out["BUY CANDIDATE"]["mean_21d_excess_pp"]
    avoid=out["AVOID CANDIDATE"]["mean_21d_excess_pp"]
    return {
        "experiment_id":EXPERIMENT,
        "policy_version":decision_research.VERSION,
        "signal_version":signals.SIGNAL_VERSION,
        "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
        "split":split,
        "signal_horizon_sessions":H,
        "paper_entry":"next_session_adjusted_close",
        "paper_exit":"signal_plus_21_sessions_adjusted_close",
        "paper_cost_roundtrip_bps":float(cost_bps),
        "signal_months":len(monthly),
        "stock_months_total":len(rows),
        "stock_months_rated":len(rated),
        "rated_coverage_fraction":len(rated)/len(rows) if rows else 0,
        "classification_counts":dict(count),
        "group_metrics":out,
        "buy_minus_avoid_mean_excess_pp":(buy-avoid if buy is not None and avoid is not None else None),
        "monthly":monthly,
        "decision_authorized":False,
        "limitations":[
            "Retrospective stock universe and adjusted-price vendor effects are unaudited",
            "2021-2022 validation and 2023+ test already informed research; NOT independent holdouts",
            "Stock-month observations overlap and are cross-sectionally correlated",
            "Next-close adjusted-price paper returns are not executable fills",
            "25 bps reference friction is not a calibrated execution cost",
            "Selection outcome comparison is not a tradable portfolio or CAGR",
            "HOLD/WATCH has no objectively correct binary outcome; tracked separately",
            "No fundamental, valuation, portfolio holding or suitability data",
            "No production Buy/Hold/Sell authorization or automated trades",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--history",default="history")
    p.add_argument("--split",choices=tuple(SPLITS),default="validation")
    p.add_argument("--cost-bps",type=float,default=COST_BPS_DEFAULT)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    import backtest_v82 as bt
    sectors={record["ticker"]:record["sector"] for record in bt.read_master(args.master)
             if record["ticker"] not in {"CHRD","NCMI","NWE"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Expected frozen 107-stock universe, 11 sectors")
    prices=bt.load_prices(args.history,["SPY"]+list(sectors))
    result=replay(prices,split=args.split,cost_bps=args.cost_bps)
    result["master_sha256"]=sha256(args.master)
    result["source_policy_sha256"]=sha256(Path(decision_research.__file__))
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
    print(json.dumps({
        "status":"DEVELOPMENT_REPLAY_ONLY",
        "output":str(output),
        "signal_months":result["signal_months"],
        "stock_months_rated":result["stock_months_rated"],
        "rated_coverage_fraction":result["rated_coverage_fraction"],
        "classification_counts":result["classification_counts"],
        "group_metrics":result["group_metrics"],
        "buy_minus_avoid_mean_excess_pp":result["buy_minus_avoid_mean_excess_pp"],
        "decision_authorized":False,
    },indent=2,allow_nan=False))


if __name__=="__main__":
    main()
