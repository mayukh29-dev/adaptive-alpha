"""AA-PREDICT-005: read-only concentration, execution-cost, and robustness audit.

Uses complete AA-PREDICT-004 JSONs (NOT the console summary), plus local
adjusted closes for alternative paper execution paths. Does not train or
retune predictive models, generate live signals, overwrite historical
outputs, or modify frozen V10. All 2021+ data have been consulted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = "AA-PREDICT-005"
ARMS = ("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge",
        "v2_hybrid_direction","v2_hybrid_rank","ranking_direction_agreement")
BUY = "BUY CANDIDATE"
COST_BPS = (0.,25.,50.,100.)
WEIGHTING = ("equal_stock","equal_sector","sector_cap_25pct")
SELECTED = ("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge","v2_hybrid_rank")
MAX_DECOMPOSITION = 10


def filehash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def verify_report(path,split):
    report=json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("experiment_id")!="AA-PREDICT-004"
        or report.get("evidence_class")!="DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED"
        or report.get("decision_authorized") is not False
        or report.get("split")!=split):
        raise ValueError("Invalid AA-PREDICT-004 report provenance/split")
    records=report.get("model_predictions")
    portfolios=report.get("nonoverlapping_monthly_paper_buy_baskets")
    if not isinstance(records,list) or not isinstance(portfolios,dict):
        raise ValueError("Need complete AA-PREDICT-004 JSON, not console summary")
    months_by_arm={}
    keys=set()
    for r in records:
        if not isinstance(r,dict):raise ValueError("Invalid stock-level record")
        if r.get("arm") not in ARMS or r.get("candidate") not in (
             BUY,"HOLD / WATCH","AVOID CANDIDATE"):
            raise ValueError("Unexpected model or candidate")
        m,t,a=r["signal_date"],r["ticker"],r["arm"]
        key=(a,m,t)
        if key in keys:raise ValueError("Duplicate prediction")
        keys.add(key)
        if not r.get("sector") or not r.get("entry_date"):
            raise ValueError("Missing audited sector or entry date")
        if r.get("train_last_maturity_date","9999")>m:
            raise ValueError("Training label maturity breach")
        months_by_arm.setdefault(a,set()).add(m)
    if set(months_by_arm)!=set(ARMS):
        raise ValueError("Incomplete model coverage")
    common=months_by_arm[ARMS[0]]
    if len(common)<6 or any(d!=common for d in months_by_arm.values()):
        raise ValueError("Signal dates are not aligned across model arms")
    for arm in ARMS:
        if arm not in portfolios or not portfolios[arm].get("monthly"):
            raise ValueError(f"Missing original monthly portfolio for {arm}")
        if len(portfolios[arm]["monthly"])!=len(common)-1:
            raise ValueError("Original portfolio months do not align")
    return report


def weights(rows,method):
    chosen=[r for r in rows if r["candidate"]==BUY]
    if not chosen:return {}
    tickers=[r["ticker"] for r in chosen]
    if len(set(tickers))!=len(tickers):
        raise ValueError("Duplicate selected ticker")
    if method=="equal_stock":
        return {r["ticker"]:1/len(chosen) for r in chosen}
    sector_map=defaultdict(list)
    for r in chosen:sector_map[r["sector"]].append(r["ticker"])
    if method=="equal_sector":
        return {t:1/(len(sector_map)*len(stocks)) for stocks in sector_map.values()
                for t in stocks}
    if method=="sector_cap_25pct":
        # Allocate equal-stock baseline; cap sector exposure at 25% without
        # redistributing leftover proceeds (cash at 0%). No leverage.
        baseline=1/len(chosen)
        return {t:min(len(stocks)*baseline,.25)/len(stocks)
                for stocks in sector_map.values() for t in stocks}
    raise ValueError("Unknown weighting policy")


def execute(records,prices,arm,method,cost_bps):
    if not np.isfinite(cost_bps) or cost_bps<0:
        raise ValueError("Invalid cost")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing or prices.index.tz is not None:
        raise ValueError("Invalid exchange-local price calendar")
    selected=[r for r in records if r["arm"]==arm]
    months=sorted({r["signal_date"] for r in selected})
    by_month={m:[r for r in selected if r["signal_date"]==m] for m in months}
    path=1.
    peak=1.
    prev={}
    logs=[]
    contributions=defaultdict(float)
    for j in range(len(months)-1):
        now,later=by_month[months[j]],by_month[months[j+1]]
        a,b=now[0]["entry_date"],later[0]["entry_date"]
        start,end=pd.Timestamp(a),pd.Timestamp(b)
        if start not in prices.index or end not in prices.index or end<=start:
            raise ValueError(f"Missing/invalid next-close execution dates: {a}, {b}")
        current=weights(now,method)
        if sum(current.values())>1+1e-10:
            raise ValueError("Leverage or invalid weights")
        turnover=sum(abs(current.get(t,0)-prev.get(t,0)) for t in set(current)|set(prev))
        gross=0.
        for ticker,w in current.items():
            x=float(prices.at[start,ticker]);y=float(prices.at[end,ticker])
            if not np.isfinite([x,y]).all() or min(x,y)<=0:
                raise ValueError(f"{ticker}: missing later executable price; audit")
            gain=w*(y/x-1)
            gross+=gain
            contributions[ticker]+=gain
        cost=turnover*cost_bps/10000
        net=gross-cost
        if net<=-1:raise ValueError("Invalid simulated period return")
        spy0=float(prices.at[start,"SPY"]);spy1=float(prices.at[end,"SPY"])
        if not np.isfinite([spy0,spy1]).all() or min(spy0,spy1)<=0:
            raise ValueError("Missing benchmark price")
        path*=1+net
        peak=max(peak,path)
        logs.append({"signal_date":months[j],"entry_date":a,"exit_date":b,
                    "n_holdings":len(current),"invested_fraction":sum(current.values()),
                    "turnover":turnover,"gross_return":gross,"net_return":net,
                    "cost":cost,"equity":path,"drawdown":path/peak-1,
                    "spy_return":spy1/spy0-1})
        prev=current
    if not logs:raise ValueError("Insufficient matched monthly periods")
    years=(pd.Timestamp(logs[-1]["exit_date"])-pd.Timestamp(logs[0]["entry_date"])).days/365.25
    if years<=0:raise ValueError("Invalid period")
    biggest=sorted(contributions.items(),key=lambda q:-q[1])[:MAX_DECOMPOSITION]
    worst=sorted(logs,key=lambda q:q["net_return"])[:5]
    return {"weighting":method,"cost_bps":cost_bps,
            "periods":len(logs),
            "total_return_pct":(path-1)*100,
            "cagr_pct":(path**(1/years)-1)*100,
            "max_drawdown_pct":min(r["drawdown"] for r in logs)*100,
            "cash_months":sum(r["n_holdings"]==0 for r in logs),
            "average_invested_fraction":float(np.mean([r["invested_fraction"] for r in logs])),
            "total_turnover":sum(r["turnover"] for r in logs),
            "worst_five_months":worst,
            "top_positive_ticker_gross_period_contributors":biggest,
            "positive_contribution_total":float(sum(max(v,0) for v in contributions.values())),
            "top_five_share_of_positive_gross_contributions":(
                 float(sum(max(v,0) for _,v in biggest[:5])/
                       sum(max(v,0) for v in contributions.values()))
                 if sum(max(v,0) for v in contributions.values())>0 else None),
            "monthly":logs}


def agreement_audit(records):
    by={}
    for r in records:
        key=(r["signal_date"],r["ticker"])
        by.setdefault(key,{})[r["arm"]]=r["candidate"]
    confusion=defaultdict(int)
    buys_lost=0
    for item in by.values():
        if set(item)!=set(ARMS):raise ValueError("Unmatched stock-model rows")
        direction=item["v2_hybrid_direction"]
        ranked=item["v2_hybrid_rank"]
        agreed=item["ranking_direction_agreement"]
        expected=direction if direction==ranked and direction!= "HOLD / WATCH" else "HOLD / WATCH"
        if agreed!=expected:raise ValueError("Agreement labels do not match fixed policy")
        confusion[f"{direction} | {ranked} | {agreed}"]+=1
        if direction==BUY and agreed!=BUY:buys_lost+=1
    return {
        "stock_months":len(by),
        "direction_buy_removed_by_ranking":buys_lost,
        "direction_buys_identical_to_agreement":buys_lost==0,
        "joint_label_counts":dict(confusion),
    }


def sector_concentration(records):
    output={}
    for arm in ARMS:
        chosen=[r for r in records if r["arm"]==arm and r["candidate"]==BUY]
        by_sector=defaultdict(list)
        by_ticker=defaultdict(list)
        for r in chosen:
            by_sector[r["sector"]].append(r)
            by_ticker[r["ticker"]].append(r)
        output[arm]={
            "buy_stock_months":len(chosen),
            "sector_counts":{k:len(v) for k,v in sorted(by_sector.items())},
            "top_sector_buy_share":max((len(v)/len(chosen) for v in by_sector.values()),default=None),
            "top_tickers_by_buy_frequency":sorted(
                [{"ticker":t,"buy_months":len(v),"sector":v[0]["sector"]}
                 for t,v in by_ticker.items()],
                key=lambda x:(-x["buy_months"],x["ticker"]))[:10],
        }
    return output


def run(va_path,te_path,prices):
    va=verify_report(va_path,"validation")
    te=verify_report(te_path,"test")
    if not isinstance(prices.index,pd.DatetimeIndex) or prices.index.tz is not None:
        raise ValueError("Missing daily price calendar")
    output={}
    for split,source in (("validation",va),("test",te)):
        records=source["model_predictions"]
        alternatives={}
        for arm in SELECTED:
            methods={}
            for method in WEIGHTING:
                methods[method]={str(int(cost))+"bps":execute(records,prices,arm,method,cost)
                                 for cost in COST_BPS}
            alternatives[arm]=methods
            # Guard parity with original untouched AA-004 25bps equal-stock
            prior=source["nonoverlapping_monthly_paper_buy_baskets"][arm]
            actual=methods["equal_stock"]["25bps"]
            for key in ("cagr_pct","max_drawdown_pct","total_return_pct"):
                if not np.isclose(actual[key],prior[key],atol=1e-8,rtol=1e-8):
                    raise ValueError(f"Original AA-004 parity mismatch: {split}/{arm}/{key}")
        output[split]={
            "agreement_redundancy":agreement_audit(records),
            "sector_buy_exposure":sector_concentration(records),
            "paper_portfolio_sensitivity":alternatives,
        }
    return {
        "experiment_id":EXPERIMENT,
        "status":"EXPLORATORY_ROBUSTNESS_AUDIT_ONLY",
        "decision_authorized":False,
        "sources":{"validation_sha256":filehash(va_path),
                   "test_sha256":filehash(te_path)},
        "cost_scenarios_bps":list(COST_BPS),
        "weighting_scenarios":list(WEIGHTING),
        "results":output,
        "warnings":[
            "Previously consulted 2021+ periods are not independent research holdouts",
            "Retrospective universe and sectors; corporate actions and adjusted price integrity not certified",
            "Monthly equal-stock and equal-sector paper portfolios, not executable trading results",
            "Sector cap retains unallocated weights as 0%-return cash; no leverage",
            "Fixed weight turnover approximates costs; previous weights do not drift intra-period",
            "No intraday fills, spread, short sales, taxes, market impact, or dynamic transaction costs",
            "Ticker contribution is sum of un-compounded gross monthly arithmetic P&L, not compound attribution",
            "Agreement policy chosen after consulting data; no live deployment authorization",
        ],
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--validation",default="aa_predict_004_validation.json")
    ap.add_argument("--test",default="aa_predict_004_consulted_test.json")
    ap.add_argument("--history",default="history")
    ap.add_argument("--master",default="data/master_110.csv")
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    import backtest_v82 as bt
    members=bt.read_master(args.master)
    sectors={r["ticker"]:r["sector"] for r in members
             if r["ticker"] not in {"NWE","CHRD","NCMI"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Expected 107-sector study universe")
    p=bt.load_prices(args.history,["SPY"]+list(sectors))
    report=run(args.validation,args.test,p)
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    summary={}
    for split,data in report["results"].items():
        summary[split]={
            "agreement_redundancy":data["agreement_redundancy"],
            "sector_exposure":{a:{"top_sector_buy_share":v["top_sector_buy_share"],
                                  "buy_stock_months":v["buy_stock_months"]}
                               for a,v in data["sector_buy_exposure"].items()},
            "paper_cagr_by_cost":{a:{
                method:{c:round(p["cagr_pct"],3) for c,p in costs.items()}
                for method,costs in methods.items()}
                for a,methods in data["paper_portfolio_sensitivity"].items()},
        }
    print(json.dumps({"status":report["status"],"experiment_id":EXPERIMENT,
                      "output":str(target),"summary":summary,
                      "decision_authorized":False},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
