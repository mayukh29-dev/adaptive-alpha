"""Diagnose blocked adjusted-price overlaps without changing any historical files.

Read the failed symbols from a staged refresh manifest, redownload each one,
and report if old-to-new adjusted-close ratios are nearly constant across dates.
A near-constant factor is *consistent with* cumulative corporate-action
adjustment, not independent confirmation of its correctness.

Usage:
 python diagnose_v10_revisions.py --staging v10_refresh_staging_02
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def ratio_diagnostics(old: pd.Series, new: pd.Series):
    overlap=old.index.intersection(new.index)
    if len(overlap)<10:
        raise ValueError(f"Only {len(overlap)} overlapping dates")
    a=old.loc[overlap].astype(float).to_numpy()
    b=new.loc[overlap].astype(float).to_numpy()
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and np.all(a>0) and np.all(b>0)):
        raise ValueError("Nonpositive/nonfinite adjusted closes")
    ratio=b/a
    factor=float(np.median(ratio))
    relative_deviation=np.abs(ratio/factor-1)
    return {
        "overlap_days":len(overlap),
        "median_new_over_old_factor":factor,
        "median_revision_pct":(factor-1)*100,
        "minimum_revision_pct":float((ratio.min()-1)*100),
        "maximum_revision_pct":float((ratio.max()-1)*100),
        "max_deviation_from_constant_factor_pct":float(relative_deviation.max()*100),
        "p95_deviation_from_constant_factor_pct":float(np.quantile(relative_deviation,.95)*100),
        "first_overlap_date":str(overlap[0].date()),
        "last_overlap_date":str(overlap[-1].date()),
        "first_date_ratio":float(ratio[0]),
        "last_date_ratio":float(ratio[-1]),
        "pattern":"NEAR_CONSTANT_FACTOR" if relative_deviation.max()<0.0005
                  else "VARIABLE_FACTOR_REQUIRES_REVIEW",
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history")
    p.add_argument("--staging",default="v10_refresh_staging_02")
    p.add_argument("--output",default="v10_revision_diagnostics.csv")
    p.add_argument("--lookback-days",type=int,default=120)
    args=p.parse_args()
    from refresh_v10_history import read_prices, normalize_vendor
    import yfinance as yf
    manifest=json.loads((Path(args.staging)/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status")!="BLOCKED":
        raise ValueError("Expected a blocked staging manifest")
    blocked=[item["ticker"] for item in manifest["items"]
             if item["status"]=="failed" and not item["ticker"].startswith("__")]
    records=[]
    for i,ticker in enumerate(blocked,1):
        print(f"[{i}/{len(blocked)}] Diagnosing {ticker}",flush=True)
        record={"ticker":ticker}
        try:
            old=read_prices(Path(args.history)/f"{ticker}.csv")
            start=(old.index[-1]-pd.Timedelta(days=args.lookback_days)).date().isoformat()
            raw=yf.Ticker(ticker).history(start=start,interval="1d",
                                          auto_adjust=True,actions=False,
                                          repair=False,raise_errors=True)
            latest=normalize_vendor(raw,ticker)
            record.update(ratio_diagnostics(old,latest))
            record["old_last_date"]=str(old.index[-1].date())
            record["vendor_last_date"]=str(latest.index[-1].date())
            record["status"]="diagnosed"
        except Exception as exc:
            record["status"]="failed"
            record["error"]=str(exc)
        records.append(record)
    output=Path(args.output)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose new --output")
    pd.DataFrame(records).to_csv(output,index=False)
    print(json.dumps({
        "output":str(output),"tickers_checked":len(blocked),
        "near_constant":sum(r.get("pattern")=="NEAR_CONSTANT_FACTOR" for r in records),
        "variable_factor":sum(r.get("pattern")=="VARIABLE_FACTOR_REQUIRES_REVIEW" for r in records),
        "failed_download":sum(r["status"]=="failed" for r in records),
        "note":"Diagnostics only; no history files modified and no automatic release.",
    },indent=2))

if __name__=="__main__":
    main()
