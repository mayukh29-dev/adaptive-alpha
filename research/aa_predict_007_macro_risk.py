"""AA-PREDICT-007 — risk and macro attribution, research only.

Uses full AA-004 per-ticker decisions, AA-005 paper baseline, AA-006 market
features and optional *as-of published* macro readings via AA-006 output.
All as-of risk features are computed with prices through signal date only.
No fitted/optimized gates, performance selection, V10 edits, or trade advice.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from . import aa_predict_005_robustness as prev
    from . import aa_predict_006_regimes as regimes
except ImportError:
    import aa_predict_005_robustness as prev
    import aa_predict_006_regimes as regimes

VERSION="AA-PREDICT-007"
ARMS=regimes.ARMS
LABEL="BUY CANDIDATE"
POLICIES=("baseline","max_10pct_name","vol_80pct_exclusion",
          "vol_80pct_and_max_10pct_name")
VOL_LIMIT=.80
NAME_LIMIT=.10
COST_BPS=25.


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def assert_006(report):
    if (report.get("experiment_id")!="AA-PREDICT-006"
        or report.get("status")!="EXPLORATORY_ASOF_MARKET_REGIME_AUDIT"
        or report.get("decision_authorized") is not False):
        raise ValueError("Requires authentic exploratory AA-PREDICT-006 output")
    if set(report.get("analysis",{}))!={"validation","test"}:
        raise ValueError("Incomplete AA-006 monthly data")
    return report


def asof_stock_risk(prices,signals):
    """Trailing 63 session individual stock volatility, no future prices."""
    if (not isinstance(prices.index,pd.DatetimeIndex) or prices.index.tz is not None
        or prices.index.has_duplicates or not prices.index.is_monotonic_increasing):
        raise ValueError("Invalid exchange-local price index")
    risk={}
    for date,ticker in sorted(set(signals)):
        day=pd.Timestamp(date)
        if day not in prices.index or ticker not in prices:
            raise ValueError(f"Missing as-of price for {ticker}/{date}")
        i=prices.index.get_loc(day)
        if i<63:raise ValueError("63 full as-of stock sessions needed")
        window=prices[ticker].iloc[i-63:i+1].astype(float)
        if (len(window)!=64 or not np.isfinite(window).all()
            or (window<=0).any()):
            raise ValueError(f"Incomplete eligible stock price history {ticker}/{date}")
        returns=window.pct_change(fill_method=None).dropna().to_numpy()
        risk[(date,ticker)]=float(np.std(returns,ddof=1)*np.sqrt(252))
    return risk


def policy_weights(eligible,market_risk,policy):
    """Conservative cash for unused weight; cap does NOT redistribute."""
    if policy not in POLICIES:raise ValueError("Unrecognized policy")
    buys=[r for r in eligible if r["candidate"]==LABEL]
    if not buys:return {}
    names=[r["ticker"] for r in buys]
    if len(names)!=len(set(names)):raise ValueError("Duplicate eligible holdings")
    permitted=(buys if policy not in
        ("vol_80pct_exclusion","vol_80pct_and_max_10pct_name")
        else [r for r in buys if market_risk[(r["signal_date"],r["ticker"])]<VOL_LIMIT])
    if not permitted:return {}
    # Equal-weight the allowed selections only when exclusion is applied.
    base=1/len(permitted)
    cap=(policy in ("max_10pct_name","vol_80pct_and_max_10pct_name"))
    return {r["ticker"]:min(base,NAME_LIMIT) if cap else base for r in permitted}


def replay(records,prices,risks,arm,policy):
    """Next-session close to next-session close paper portfolio.
    Cash at 0%; cost applied per unit absolute target turnover.
    Report the same simplifying assumptions as AA-004/005.
    """
    rows=[r for r in records if r["arm"]==arm]
    months=sorted({r["signal_date"] for r in rows})
    by_date=defaultdict(list)
    for r in rows:by_date[r["signal_date"]].append(r)
    equity=1.; peak=1.; prev={}
    out=[]
    for j in range(len(months)-1):
        signals=by_date[months[j]]
        following=by_date[months[j+1]]
        entry=signals[0]["entry_date"]
        exitday=following[0]["entry_date"]
        if len(set(r["entry_date"] for r in signals))!=1:
            raise ValueError("Multiple entry dates for one signal month")
        a,b=pd.Timestamp(entry),pd.Timestamp(exitday)
        if a not in prices.index or b not in prices.index or b<=a:
            raise ValueError("Invalid next-close execution dates")
        weights=policy_weights(signals,risks,policy)
        turnover=sum(abs(weights.get(t,0)-prev.get(t,0))
                     for t in set(weights)|set(prev))
        gross=0.
        for ticker,w in weights.items():
            p0=float(prices.at[a,ticker]);p1=float(prices.at[b,ticker])
            if not np.isfinite([p0,p1]).all() or min(p0,p1)<=0:
                raise ValueError(f"Missing future execution price: {ticker}")
            gross+=w*(p1/p0-1)
        bs=float(prices.at[a,"SPY"]);be=float(prices.at[b,"SPY"])
        if not np.isfinite([bs,be]).all() or min(bs,be)<=0:
            raise ValueError("Invalid benchmark")
        net=gross-turnover*COST_BPS/10000
        if net<=-1:raise ValueError("Invalid paper portfolio return")
        equity*=1+net
        peak=max(peak,equity)
        out.append({"signal_date":months[j],"entry_date":entry,
                    "exit_date":exitday,"buy_count":len(weights),
                    "invested_fraction":sum(weights.values()),
                    "net_return":float(net),"spy_return":float(be/bs-1),
                    "turnover":float(turnover),"equity":float(equity),
                    "drawdown":float(equity/peak-1)})
        prev=weights
    if len(out)<6:raise ValueError("Not enough complete paper periods")
    years=(pd.Timestamp(out[-1]["exit_date"])-pd.Timestamp(out[0]["entry_date"])).days/365.25
    return {"cagr_pct":float((equity**(1/years)-1)*100),
            "total_return_pct":float((equity-1)*100),
            "max_drawdown_pct":float(min(r["drawdown"] for r in out)*100),
            "mean_monthly_excess_vs_spy_pp":float(100*np.mean([r["net_return"]-r["spy_return"] for r in out])),
            "months":len(out),
            "mean_invested_fraction":float(np.mean([r["invested_fraction"] for r in out])),
            "monthly":out}


def matched_condition(rows,features,axis):
    """Study conditional paper performance, not a fitted market filter."""
    groups=defaultdict(list)
    for r in rows:
        date=r["signal_date"]
        feat=features.get(date)
        if not feat:raise ValueError(f"Market feature missing {date}")
        cls=feat[axis]
        groups[cls].append(r)
    return {key:regimes.summarize_group(value)
            for key,value in sorted(groups.items())}


def join_004_005_006(paths,prices):
    path004v,path004t,path005,path006=paths
    va=prev.verify_report(path004v,"validation")
    te=prev.verify_report(path004t,"test")
    with Path(path005).open(encoding="utf-8") as f:a5=json.load(f)
    regimes.validate_005(a5)
    with Path(path006).open(encoding="utf-8") as f:a6=assert_006(json.load(f))
    # Verify AA-005 is tied to these exact AA-004 files; AA-006 tied to AA-005.
    if (a5.get("sources",{}).get("validation_sha256")!=digest(path004v)
        or a5.get("sources",{}).get("test_sha256")!=digest(path004t)
        or a6.get("source_005_sha256")!=digest(path005)):
        raise ValueError("Audit input hashes mismatch; reports are from different runs")
    records=va["model_predictions"]+te["model_predictions"]
    identifiers={(r["signal_date"],r["ticker"]) for r in records
                 if r["arm"] in ARMS and r["candidate"]==LABEL}
    risks=asof_stock_risk(prices,identifiers)
    output={}
    for split,original in (("validation",va),("test",te)):
        selected=original["model_predictions"]
        result={}
        for arm in ARMS:
            strategies={p:replay(selected,prices,risks,arm,p) for p in POLICIES}
            benchmark=a5["results"][split]["paper_portfolio_sensitivity"][arm]["equal_stock"]["25bps"]
            for name in ("cagr_pct","total_return_pct","max_drawdown_pct"):
                if not np.isclose(strategies["baseline"][name],benchmark[name],atol=1e-8):
                    raise ValueError(f"AA-004/005 baseline parity failed: {split}/{arm}/{name}")
            by_month={r["signal_date"]:r for r in a6["analysis"][split][arm]["monthly"]}
            market=a6["asof_market_features"]
            macro=a6.get("asof_macro_features")
            periods=strategies["baseline"]["monthly"]
            for row in periods:
                oldrow=by_month.get(row["signal_date"])
                if oldrow is None or not np.isclose(oldrow["net_return"],row["net_return"]):
                    raise ValueError("AA-006 baseline monthly return mismatch")
            risk_rows=[r for r in selected if r["arm"]==arm and r["candidate"]==LABEL]
            risky=sum(risks[(r["signal_date"],r["ticker"])]>=VOL_LIMIT for r in risk_rows)
            result[arm]={
                "buy_stock_months":len(risk_rows),
                "asof_stock_high_vol_buy_count":risky,
                "asof_stock_high_vol_buy_fraction":risky/len(risk_rows) if risk_rows else None,
                "portfolio_policies":strategies,
                "market_conditions":{
                    axis:matched_condition(periods,market,axis)
                    for axis in ("trend","volatility","sector_rotation_proxy")},
                "macro_conditions":{
                    axis:matched_condition(periods,macro,axis)
                    for axis in ("inflation","policy")}
                    if macro is not None else "UNAVAILABLE",
            }
        output[split]=result
    return {"experiment_id":VERSION,"status":"EXPLORATORY_POLICY_AND_MACRO_AUDIT",
            "decision_authorized":False,
            "sources":{"aa004_validation_sha256":digest(path004v),
                       "aa004_test_sha256":digest(path004t),
                       "aa005_sha256":digest(path005),"aa006_sha256":digest(path006)},
            "policy_definitions":{
                "baseline":"Unchanged 25bps equal-stock BUY",
                "max_10pct_name":"Equal stock BUY, limit every name to 10%, retain remainder as 0% cash",
                "vol_80pct_exclusion":"Omit stock with as-of 63-session annualized volatility >=80%; equal weight remaining",
                "vol_80pct_and_max_10pct_name":"Apply both gates with remaining capital in cash",
                "macro":"As-of published CPI/rate categories inherited from AA-006; unavailable if no macro data",
            },
            "results":output,
            "limitations":[
                "Exploratory after prior data inspection; no independent holdout or causal inference",
                "Never optimize historical regime or risk thresholds and claim predictive validation",
                "Stock histories/sector universe not PIT audited, delisted-stock bias remains",
                "AA-006 macro is unavailable without verified availability-dated series",
                "Stock risk computed using adjusted close daily data through signal date",
                "Risk filters do not rebalance within a month; uninvested cash earns 0%",
                "Turnover charge simplified and weights do not drift through the period",
                "No claim of executable trade prices, taxes, slippage, or independent sector-matched benchmarks",
                "No changes to frozen V10 or production decision engine",
            ]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--validation",default="aa_predict_004_validation.json")
    p.add_argument("--test",default="aa_predict_004_consulted_test.json")
    p.add_argument("--audit-005",default="aa_predict_005_robustness.json")
    p.add_argument("--audit-006",default="aa_predict_006_regimes.json")
    p.add_argument("--history",default="history")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    import backtest_v82 as bt
    members=bt.read_master(a.master)
    sectors={r["ticker"]:r["sector"] for r in members
             if r["ticker"] not in {"NWE","CHRD","NCMI"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Require original research universe")
    prices=bt.load_prices(a.history,["SPY"]+list(sectors))
    report=join_004_005_006((a.validation,a.test,a.audit_005,a.audit_006),prices)
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    summary={}
    for split,models in report["results"].items():
        summary[split]={name:{
            "buy_stock_months":data["buy_stock_months"],
            "high_vol_buy_fraction":data["asof_stock_high_vol_buy_fraction"],
            "cagr_by_policy":{policy:round(value["cagr_pct"],3)
                              for policy,value in data["portfolio_policies"].items()},
            "drawdown_by_policy":{policy:round(value["max_drawdown_pct"],3)
                              for policy,value in data["portfolio_policies"].items()},
            "macro_conditions":("available" if isinstance(data["macro_conditions"],dict)
                                else "UNAVAILABLE"),
        } for name,data in models.items()}
    print(json.dumps({"status":report["status"],"output":str(path),
                      "summary":summary,"decision_authorized":False},indent=2))


if __name__=="__main__":
    main()
