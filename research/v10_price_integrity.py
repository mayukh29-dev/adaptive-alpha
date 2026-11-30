"""Price-integrity triage for locally stored V10 adjusted closes.

This report FLAGS anomalies; it never asserts splits/errors or fixes prices.
Requires local backtest_v82.py and the same local history/master used by V10.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

def price_flags(prices: pd.DataFrame, threshold: float = .30) -> pd.DataFrame:
    """Flag large consecutive positive-price daily moves; NaNs are not forward-filled."""
    if not (0 < threshold < 1):
        raise ValueError("threshold is a return fraction between zero and one")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Expected date-indexed adjusted closes")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Prices require sorted unique dates")
    clean = prices.apply(pd.to_numeric,errors="coerce").where(lambda p:p>0)
    change = clean.pct_change(fill_method=None)
    rows=[]
    for date,ticker in zip(*np.where(change.abs().to_numpy()>threshold)):
        symbol=str(change.columns[ticker])
        stamp=change.index[date]
        previous=clean[symbol].iloc[date-1] if date>0 else np.nan
        current=clean[symbol].iloc[date]
        rows.append({
            "ticker":symbol,"date":str(stamp.date()),"prior_adjusted_close":float(previous),
            "adjusted_close":float(current),"daily_return_pct":float(change.iloc[date,ticker]*100),
            "severity":"EXTREME >100%" if abs(change.iloc[date,ticker])>1 else "LARGE",
            "status":"UNREVIEWED","independent_source":"",
            "corporate_action_check":"","disposition":"","reviewer_note":"",
        })
    return pd.DataFrame(rows,columns=[
        "ticker","date","prior_adjusted_close","adjusted_close",
        "daily_return_pct","severity","status","independent_source",
        "corporate_action_check","disposition","reviewer_note"
    ]).sort_values(["ticker","date"]).reset_index(drop=True)

def coverage(prices: pd.DataFrame) -> pd.DataFrame:
    values=prices.apply(pd.to_numeric,errors="coerce")
    rows=[]
    for ticker in values:
        p=values[ticker]
        valid=p.notna() & (p>0)
        rows.append({
            "ticker":ticker,"observations":int(valid.sum()),
            "missing_or_nonpositive":int((~valid).sum()),
            "first_valid_date":str(p.index[valid.argmax()].date()) if valid.any() else None,
            "last_valid_date":str(p.index[np.where(valid)[0][-1]].date()) if valid.any() else None,
        })
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--history",default="history")
    p.add_argument("--output",default="v10_integrity_audit")
    p.add_argument("--threshold",type=float,default=.30)
    p.add_argument("--exclude-tickers",nargs="*",default=["NWE","CHRD","NCMI"])
    args=p.parse_args()
    import backtest_v82 as bt
    master=bt.read_master(args.master)
    symbols=[r["ticker"] for r in master if r["ticker"] not in args.exclude_tickers]
    prices=bt.load_prices(args.history,["SPY"]+symbols)
    flags=price_flags(prices,args.threshold)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    flags.to_csv(out/"price_anomalies_to_review.csv",index=False)
    cov=coverage(prices)
    cov.to_csv(out/"price_coverage.csv",index=False)
    report={
        "status":"OPEN - independently review every flagged observation",
        "threshold_abs_daily_return_pct":args.threshold*100,
        "symbols_loaded":len(prices.columns),
        "flagged_observations":len(flags),
        "extreme_over_100pct":int((flags.severity=="EXTREME >100%").sum()) if len(flags) else 0,
        "incomplete_symbols":int((cov.missing_or_nonpositive>0).sum()),
        "warnings":[
            "Large price changes can be real. Flag is NOT proof of bad data.",
            "Independent corporate-action and vendor source checks are still mandatory.",
            "Price corrections must be justified, logged and re-run in V10 backtests.",
            "This script does not certify historical universe membership or delisting total returns.",
        ],
    }
    (out/"audit_summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
