"""AA-PREDICT-006: pre-specified macro/market regime attribution (development only).

Read-only study of AA-PREDICT-005 monthly 25bps equal-stock portfolios, with
as-of signal-date SPY trend/volatility and cross-sector dispersion from local
history. Optional independently sourced vintage-aware macro CSV is joined
ONLY on available_date <= the signal date. No formula fitting, trading,
lookahead event classification, or changes to V10. The 2021+ periods were
previously consulted and cannot be represented as an independent test.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

EXPERIMENT="AA-PREDICT-006"
ARMS=("v1_hybrid_ridge","v2_recovery_ridge","v2_hybrid_ridge","v2_hybrid_rank")
PERIODS=("validation","test")
UP_TREND=0.05
DOWN_TREND=-0.05
HIGH_VOL=0.25
SECTOR_DISPERSION_THRESHOLD=0.08
HIGH_INFLATION=5.0
RATE_TIGHTENING_PP=1.0


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def validate_005(raw):
    if (raw.get("experiment_id")!="AA-PREDICT-005"
        or raw.get("status")!="EXPLORATORY_ROBUSTNESS_AUDIT_ONLY"
        or raw.get("decision_authorized") is not False):
        raise ValueError("Require a complete, development-only AA-PREDICT-005 JSON")
    result=raw.get("results")
    if not isinstance(result,dict) or set(result)!=set(PERIODS):
        raise ValueError("Missing 2021-22 or 2023+ AA-005 result")
    for split in PERIODS:
        portfolios=result[split].get("paper_portfolio_sensitivity",{})
        baseline=None
        for arm in ARMS:
            row=portfolios.get(arm,{}).get("equal_stock",{}).get("25bps",{})
            months=row.get("monthly")
            if not isinstance(months,list) or len(months)<6:
                raise ValueError("Full monthly equal-stock 25bps AA-005 data required")
            dates=[r["signal_date"] for r in months]
            if dates!=sorted(set(dates)):
                raise ValueError("Unsorted/duplicate signal dates")
            if baseline is None:baseline=dates
            if dates!=baseline:raise ValueError("Models do not share the same signal months")
            for r in months:
                if not (r["signal_date"]<r["entry_date"]<r["exit_date"]):
                    raise ValueError("Invalid signal and execution timing")
                if not np.isfinite([r["net_return"],r["spy_return"],r["turnover"]]).all():
                    raise ValueError("Invalid monthly paper returns")
                if r["net_return"]<=-1 or r["spy_return"]<=-1:
                    raise ValueError("Invalid complete-month returns")
        if split=="validation" and (baseline[0][:4]!="2021" or baseline[-1][:4]!="2022"):
            raise ValueError("Validation report year mismatch")
        if split=="test" and baseline[0][:4]<"2023":
            raise ValueError("Test report starts before 2023")


def prepare_panel(prices):
    if (not isinstance(prices.index,pd.DatetimeIndex)
        or prices.index.tz is not None or prices.index.has_duplicates
        or not prices.index.is_monotonic_increasing or "SPY" not in prices):
        raise ValueError("Require unique, sorted, timezone-naive market closes and SPY")
    return prices


def asof_market(prices,dates,sectors=None):
    """As-of 63-session SPY return, backward 21-session volatility,
    and trailing 21-session cross-sector return dispersion.
    Never inspect subsequent prices for a signal-date feature.
    """
    prices=prepare_panel(prices)
    spy=prices["SPY"].astype(float)
    result={}
    for value in sorted(set(dates)):
        day=pd.Timestamp(value)
        if day not in prices.index:raise ValueError(f"Signal date not in SPY calendar: {value}")
        i=prices.index.get_loc(day)
        if i<64:raise ValueError(f"At least 64 prior sessions required: {value}")
        series=spy.iloc[i-64:i+1]
        if not np.isfinite(series).all() or (series<=0).any():
            raise ValueError(f"Missing/invalid as-of benchmark prices: {value}")
        trailing=float(series.iloc[-1]/series.iloc[-64]-1)
        daily=series.pct_change(fill_method=None).dropna()
        vol=float(daily.iloc[-21:].std(ddof=1)*np.sqrt(252))
        trend=("UPTREND" if trailing>=UP_TREND else
               "DOWNTREND" if trailing<=DOWN_TREND else "SIDEWAYS")
        volatility="HIGH_VOL" if vol>=HIGH_VOL else "LOW_VOL"
        dispersion=None
        groups=None
        if sectors is not None:
            group=defaultdict(list)
            for ticker,sector in sectors.items():
                if ticker not in prices:raise ValueError(f"Missing sector symbol: {ticker}")
                a=float(prices[ticker].iloc[i-21])
                b=float(prices[ticker].iloc[i])
                if np.isfinite([a,b]).all() and min(a,b)>0:
                    group[sector].append(b/a-1)
            if len(group)<5:raise ValueError("Fewer than five sectors with as-of prices")
            means={k:float(np.mean(v)) for k,v in group.items() if len(v)>=2}
            if len(means)<5:raise ValueError("Insufficient sector breadth for dispersion")
            dispersion=float(np.std(list(means.values()),ddof=0))
            groups=len(means)
        result[value]={
            "signal_date":value,
            "spy_prior_63_session_return":trailing,
            "spy_trailing_21_session_annualized_vol":vol,
            "trend":trend,"volatility":volatility,
            "sector_dispersion_21_session":dispersion,
            "sector_count":groups,
            "sector_rotation_proxy":(
                "HIGH_DISPERSION" if dispersion>=SECTOR_DISPERSION_THRESHOLD
                else "LOW_DISPERSION") if dispersion is not None else "UNAVAILABLE",
        }
    return result


def read_macro(path):
    """Require publication/availability dates, not observation dates alone.

    Columns available_date, cpi_yoy_pct, policy_rate_pct.
    Blank numeric cells may be forward-carried from earlier disclosures.
    Macro observations do not claim point-in-time vintages unless supplied
    by user from a verified historical publication archive.
    """
    frame=pd.read_csv(path,dtype={"available_date":"string"})
    needed={"available_date","cpi_yoy_pct","policy_rate_pct"}
    if not needed.issubset(frame):
        raise ValueError("Macro CSV must provide available_date,cpi_yoy_pct,policy_rate_pct")
    if frame.empty:raise ValueError("Empty macro availability table")
    frame["available_date"]=pd.to_datetime(frame["available_date"],errors="raise")
    if frame["available_date"].dt.tz is not None:
        raise ValueError("Expected timezone-naive availability dates")
    if frame["available_date"].isna().any() or frame["available_date"].duplicated().any():
        raise ValueError("Duplicate/missing available_date")
    frame=frame.sort_values("available_date")
    for c in ("cpi_yoy_pct","policy_rate_pct"):
        frame[c]=pd.to_numeric(frame[c],errors="coerce")
        if np.isinf(frame[c]).any():raise ValueError(f"Nonfinite macro values {c}")
        frame[c]=frame[c].ffill()
    if frame[["cpi_yoy_pct","policy_rate_pct"]].isna().all().all():
        raise ValueError("Macro file has no usable observations")
    return frame.reset_index(drop=True)


def macro_regimes(frame,dates):
    output={}
    for date in sorted(set(dates)):
        day=pd.Timestamp(date)
        known=frame.loc[frame["available_date"]<=day]
        if known.empty:
            output[date]={"inflation":"UNAVAILABLE","policy":"UNAVAILABLE",
                          "cpi_yoy_pct":None,"policy_rate_pct":None,
                          "rate_6m_change_pp":None,"last_available_date":None}
            continue
        current=known.iloc[-1]
        cpi=current["cpi_yoy_pct"]
        rate=current["policy_rate_pct"]
        earlier=frame.loc[frame["available_date"]<=day-pd.DateOffset(months=6)]
        prev_rate=earlier.iloc[-1]["policy_rate_pct"] if len(earlier) else np.nan
        delta=float(rate-prev_rate) if pd.notna(rate) and pd.notna(prev_rate) else None
        inflation=("HIGH_INFLATION" if float(cpi)>=HIGH_INFLATION else "LOW_INFLATION"
                   ) if pd.notna(cpi) else "UNAVAILABLE"
        policy=("TIGHTENING" if delta>=RATE_TIGHTENING_PP else "NOT_TIGHTENING"
                ) if delta is not None else "UNAVAILABLE"
        output[date]={"inflation":inflation,"policy":policy,
                      "cpi_yoy_pct":float(cpi) if pd.notna(cpi) else None,
                      "policy_rate_pct":float(rate) if pd.notna(rate) else None,
                      "rate_6m_change_pp":delta,
                      "last_available_date":str(current["available_date"].date())}
    return output


def summarize_group(rows):
    """One decision period is one observation; no independence claims."""
    if not rows:return {"months":0}
    gross=np.array([r["net_return"] for r in rows],float)
    excess=np.array([r["net_return"]-r["spy_return"] for r in rows],float)
    return {"months":len(rows),
            "positive_month_fraction":float(np.mean(gross>0)),
            "mean_monthly_return_pct":float(np.mean(gross)*100),
            "mean_monthly_excess_vs_spy_pp":float(np.mean(excess)*100),
            "median_monthly_excess_vs_spy_pp":float(np.median(excess)*100),
            "fraction_beating_spy":float(np.mean(excess>0)),
            "compounded_period_return_pct":float((np.prod(1+gross)-1)*100),
            "worst_monthly_return_pct":float(np.min(gross)*100)}


def compare_report(report,market,macro=None):
    output={}
    for split in PERIODS:
        output[split]={}
        for arm in ARMS:
            months=report["results"][split]["paper_portfolio_sensitivity"][arm]["equal_stock"]["25bps"]["monthly"]
            byyear=defaultdict(list)
            regimes=defaultdict(lambda:defaultdict(list))
            augmented=[]
            for r in months:
                key=r["signal_date"]
                if key not in market:raise ValueError("Missing as-of market feature")
                features=market[key]
                macro_row=macro[key] if macro is not None else None
                record={"signal_date":key,"entry_date":r["entry_date"],
                        "net_return":r["net_return"],"spy_return":r["spy_return"],
                        "excess_vs_spy":r["net_return"]-r["spy_return"],
                        "trend":features["trend"],"volatility":features["volatility"],
                        "sector_rotation_proxy":features["sector_rotation_proxy"],
                        "inflation":macro_row["inflation"] if macro_row else "UNAVAILABLE",
                        "policy":macro_row["policy"] if macro_row else "UNAVAILABLE"}
                augmented.append(record)
                byyear[r["entry_date"][:4]].append(record)
                for axis in ("trend","volatility","sector_rotation_proxy","inflation","policy"):
                    regimes[axis][record[axis]].append(record)
            output[split][arm]={
                "all":summarize_group(augmented),
                "entry_year":{year:summarize_group(group) for year,group in sorted(byyear.items())},
                "regimes":{axis:{value:summarize_group(group) for value,group in sorted(classes.items())}
                           for axis,classes in regimes.items()},
                "monthly":augmented,
                "worst_five_vs_spy":sorted(augmented,key=lambda r:r["excess_vs_spy"])[:5],
            }
    return output


def run(path,prices,sectors=None,macro_csv=None):
    with Path(path).open(encoding="utf-8") as f:source=json.load(f)
    validate_005(source)
    dates=[r["signal_date"]
           for split in PERIODS
           for r in source["results"][split]["paper_portfolio_sensitivity"][ARMS[0]]["equal_stock"]["25bps"]["monthly"]]
    market=asof_market(prices,dates,sectors)
    macro_frame=read_macro(macro_csv) if macro_csv else None
    macro=macro_regimes(macro_frame,dates) if macro_frame is not None else None
    return {
        "experiment_id":EXPERIMENT,
        "status":"EXPLORATORY_ASOF_MARKET_REGIME_AUDIT",
        "decision_authorized":False,
        "source_005_sha256":file_hash(path),
        "macro_csv_sha256":file_hash(macro_csv) if macro_csv else None,
        "macro_data_available":macro is not None,
        "definitions":{
            "trend":"trailing 63-session SPY return ≥+5%, ≤-5%, otherwise sideways",
            "volatility":"as-of trailing 21-session daily SPY volatility annualized, high ≥25%",
            "rotation":"population SD of as-of trailing 21-session equal-stock sector means, high ≥8 percentage points",
            "inflation":"last published/available CPI YoY ≥5%; only if dated macro CSV provided",
            "policy":"last available policy rate minus value available six calendar months before signal ≥1 percentage point",
        },
        "asof_market_features":market,
        "asof_macro_features":macro,
        "analysis":compare_report(source,market,macro),
        "limitations":[
            "No causal inference from regimes or year groups",
            "2021-2026 periods were repeatedly consulted, not independent test evidence",
            "Portfolio paper returns use future next-close-to-next-close interval, regimes use past signal-date information",
            "Macro inflation and rates UNAVAILABLE unless user provides historically available dated releases",
            "Macro CSV uses supplied values; revisions and true publication timing require independent audit",
            "No 2020 COVID shock in reported AA-005 monthly portfolio period; 2022 is not synonymous with COVID",
            "Sector membership is retrospective, and dispersion uses current research universe",
            "Comparisons have small/non-independent samples and do not correct for many regime hypotheses",
            "SPY is a broad index benchmark, not a sector-matched counterfactual",
            "No model changes, decision release or live trading authorization",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audit",default="aa_predict_005_robustness.json")
    p.add_argument("--history",default="history")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--macro",default=None,help="OPTIONAL CSV: available_date,cpi_yoy_pct,policy_rate_pct")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    import backtest_v82 as bt
    sectors={r["ticker"]:r["sector"] for r in bt.read_master(a.master)
             if r["ticker"] not in {"NWE","CHRD","NCMI"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Expected 107-stock retrospective sector universe")
    prices=bt.load_prices(a.history,["SPY"]+list(sectors))
    report=run(a.audit,prices,sectors,macro_csv=a.macro)
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    summary={}
    for split,arms in report["analysis"].items():
        summary[split]={}
        for arm,payload in arms.items():
            summary[split][arm]={
                "entry_year":{year:{
                    "months":x["months"],"period_return_pct":round(x["compounded_period_return_pct"],2),
                    "mean_excess_vs_spy_pp":round(x["mean_monthly_excess_vs_spy_pp"],2)}
                    for year,x in payload["entry_year"].items()},
                "trend":{"n":{k:x["months"] for k,x in payload["regimes"]["trend"].items()},
                         "mean_excess_pp":{k:round(x["mean_monthly_excess_vs_spy_pp"],2)
                             for k,x in payload["regimes"]["trend"].items()}},
                "volatility":{"n":{k:x["months"] for k,x in payload["regimes"]["volatility"].items()},
                              "mean_excess_pp":{k:round(x["mean_monthly_excess_vs_spy_pp"],2)
                                  for k,x in payload["regimes"]["volatility"].items()}},
            }
    print(json.dumps({
        "status":report["status"],"output":str(path),
        "macro_data_available":report["macro_data_available"],
        "summary":summary,"decision_authorized":False,
    },indent=2,allow_nan=False))


if __name__=="__main__":
    main()
