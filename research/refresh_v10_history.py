"""Stage a cautious Yahoo adjusted-close refresh for the V10 forward ledger.

Never modifies original history/. Creates refreshed copies in forward_history/
only after all 108 symbols pass audits and --apply is requested.

Plan:
  python refresh_v10_history.py           # downloads -> staging + manifest
  python refresh_v10_history.py --apply   # promotes reviewed staging atomically

The provider may revise older adjusted closes after dividends or splits.
Overlap disagreement blocks promotion; do not bypass it without an independent
corporate-action and price-series reconciliation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

COLS=["date","adj_close"]


def read_prices(path):
    data=pd.read_csv(path)
    if list(data.columns)!=COLS:
        raise ValueError(f"{path}: expected exactly date,adj_close columns")
    dates=pd.to_datetime(data.date,errors="raise")
    values=pd.to_numeric(data.adj_close,errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{path}: dates must be unique, sorted and valid")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or (values<=0).any():
        raise ValueError(f"{path}: adjusted closes must be finite and positive")
    return pd.Series(values.to_numpy(dtype=float),index=pd.DatetimeIndex(dates),dtype=float)


def sha256(path):
    hasher=hashlib.sha256()
    with open(path,"rb") as handle:
        for chunk in iter(lambda:handle.read(1<<18),b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_vendor(raw,ticker):
    if raw is None or raw.empty or "Close" not in raw:
        raise ValueError(f"{ticker}: empty vendor response or missing Close column")
    dateindex=pd.DatetimeIndex(raw.index)
    if dateindex.tz is not None:
        dateindex=dateindex.tz_localize(None)
    dates=dateindex.normalize()
    values=pd.to_numeric(raw["Close"],errors="coerce")
    valid=np.isfinite(values.to_numpy(dtype=float)) & (values.to_numpy(dtype=float)>0)
    if not valid.all():
        raise ValueError(f"{ticker}: vendor supplied missing or invalid adjusted closes")
    result=pd.Series(values.to_numpy(dtype=float),index=dates)
    if result.index.has_duplicates or not result.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: vendor dates duplicated or unordered")
    return result


def compare_and_stage(previous, vendor, ticker, tolerance=0.005, min_overlap=10):
    """Return candidate extension and audit. Do not silently rewrite overlap."""
    if not (0<tolerance<1):
        raise ValueError("Invalid revision tolerance")
    common=previous.index.intersection(vendor.index)
    if len(common)<min_overlap:
        raise ValueError(f"{ticker}: only {len(common)} overlapping daily observations; need {min_overlap}")
    old=previous.loc[common].to_numpy(dtype=float)
    new=vendor.loc[common].to_numpy(dtype=float)
    rel=np.abs(new/old-1)
    disagreement=int((rel>tolerance).sum())
    newest=vendor.loc[vendor.index>previous.index[-1]]
    if disagreement:
        raise ValueError(f"{ticker}: {disagreement} overlap price revisions over {tolerance*100:.2f}%; "
                         "manual corporate-action reconciliation required")
    if len(newest)==0:
        raise ValueError(f"{ticker}: vendor has no new adjusted-price observations")
    combined=pd.concat([previous,newest])
    if combined.index.has_duplicates or not combined.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: invalid combined calendar")
    audit={
        "ticker":ticker,"last_old_date":str(previous.index[-1].date()),
        "last_new_date":str(combined.index[-1].date()),
        "overlap_days":len(common),"max_overlap_relative_pct":float(rel.max()*100),
        "new_sessions":len(newest),"old_observations":len(previous),
        "candidate_observations":len(combined),
    }
    return combined,audit


def write_csv(series,path):
    frame=pd.DataFrame({"date":series.index.strftime("%Y-%m-%d"),
                        "adj_close":series.to_numpy(dtype=float)})
    frame.to_csv(path,index=False,float_format="%.12g")


def symbols_from_master(master):
    import backtest_v82 as bt
    master_entries=bt.read_master(master)
    excluded={"NWE","CHRD","NCMI"}
    stocks=[entry["ticker"] for entry in master_entries if entry["ticker"] not in excluded]
    if len(stocks)!=107 or len(set(stocks))!=107:
        raise ValueError(f"Unexpected V10 universe of {len(stocks)} stocks")
    return ["SPY"]+stocks


def stage(history,master,staging,lookback_days,threshold):
    import yfinance as yf
    if lookback_days<45:
        raise ValueError("Lookback must be at least 45 calendar days")
    if staging.exists():
        raise FileExistsError(f"{staging} already exists. Preserve it for audit; choose a new --staging.")
    staging.mkdir(parents=True)
    symbols=symbols_from_master(master)
    results=[]
    for idx,ticker in enumerate(symbols,1):
        entry={"ticker":ticker,"status":"failed"}
        try:
            oldpath=history/f"{ticker}.csv"
            old=read_prices(oldpath)
            start=(old.index[-1]-pd.Timedelta(days=lookback_days)).date().isoformat()
            print(f"[{idx}/{len(symbols)}] Downloading {ticker} from {start}",flush=True)
            # yfinance Ticker.history() with auto_adjust=True returns adjusted Close.
            raw=yf.Ticker(ticker).history(start=start,interval="1d",
                                          auto_adjust=True,actions=False,
                                          repair=False,raise_errors=True)
            vendor=normalize_vendor(raw,ticker)
            proposal,audit=compare_and_stage(old,vendor,ticker,threshold)
            write_csv(proposal,staging/f"{ticker}.csv")
            entry.update(audit)
            entry["status"]="staged"
            entry["source_sha256"]=sha256(oldpath)
            entry["candidate_sha256"]=sha256(staging/f"{ticker}.csv")
        except Exception as exc:
            entry["reason"]=str(exc)
            print(f"  BLOCKED {ticker}: {exc}",flush=True)
        results.append(entry)
    ready=all(r["status"]=="staged" for r in results)
    date_spy=next((r.get("last_new_date") for r in results if r["ticker"]=="SPY"),None)
    if ready:
        spy=read_prices(staging/"SPY.csv")
        # No assumption that every historical stock has an observation on every SPY day.
        # Yet every stock must have the latest completed SPY session before release.
        stale=[r["ticker"] for r in results if r["ticker"]!="SPY"
               and r["last_new_date"]!=date_spy]
        if stale:
            ready=False
            results.append({"status":"failed","ticker":"__calendar__",
                            "reason":"Tickers not on latest SPY price date: "+", ".join(stale)})
    manifest={
        "status":"READY_FOR_REVIEW" if ready else "BLOCKED",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "history":str(history.resolve()),"master":str(master.resolve()),
        "lookback_days":lookback_days,"revision_threshold_pct":threshold*100,
        "provider":"Yahoo Finance through yfinance, auto_adjust=True, repair=False",
        "symbols_expected":len(symbols),"symbols_staged":sum(r["status"]=="staged" for r in results),
        "spy_last_date":date_spy,"items":results,
        "warnings":[
            "Original historical CSVs not modified",
            "Prices are vendor-adjusted and not independently audited",
            "Difference below threshold is not proof of equality or economic comparability",
            "New price data can contain corporate-action revisions and anomalous events",
            "Never use proposed data to relabel prior snapshots or rewrite prior outcomes",
        ]
    }
    (staging/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"status":manifest["status"],"staged":manifest["symbols_staged"],
                      "required":len(symbols),"spy_last_date":date_spy,
                      "manifest":str(staging/"manifest.json")},indent=2))
    return manifest


def apply(history,master,staging,target):
    manifestpath=staging/"manifest.json"
    manifest=json.loads(manifestpath.read_text(encoding="utf-8"))
    if manifest.get("status")!="READY_FOR_REVIEW":
        raise ValueError("Staged run blocked; resolve and rerun. No files promoted.")
    if Path(manifest["history"]).resolve()!=history.resolve():
        raise ValueError("Staging is from a different history folder")
    symbols=symbols_from_master(master)
    items={row["ticker"]:row for row in manifest["items"]}
    if set(items)!=set(symbols):
        raise ValueError("Unexpected staging symbol list")
    if target.exists():
        raise FileExistsError(f"{target} exists; refusing to overwrite or merge.")
    # Verify every staged candidate and original source are unchanged since the audit.
    for ticker in symbols:
        item=items[ticker]
        if item["status"]!="staged":
            raise ValueError(f"Unstaged symbol: {ticker}")
        original=history/f"{ticker}.csv"
        candidate=staging/f"{ticker}.csv"
        if sha256(original)!=item["source_sha256"] or sha256(candidate)!=item["candidate_sha256"]:
            raise ValueError(f"{ticker}: source/candidate modified after staging")
        read_prices(candidate)
    # Create separate directory; never rewrite the original history.
    temp=Path(tempfile.mkdtemp(prefix="forward_history_staging_",dir=str(target.parent.resolve())))
    try:
        for ticker in symbols:
            shutil.copy2(staging/f"{ticker}.csv",temp/f"{ticker}.csv")
        (temp/"refresh_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        temp.rename(target)
    except Exception:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    print(json.dumps({"status":"PROMOTED_SEPARATE_FORWARD_HISTORY",
                      "directory":str(target.resolve()),
                      "original_untouched":str(history.resolve())},indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--staging",default="v10_refresh_staging")
    p.add_argument("--target",default="forward_history")
    p.add_argument("--lookback-days",type=int,default=120)
    p.add_argument("--revision-threshold",type=float,default=.005)
    p.add_argument("--apply",action="store_true")
    args=p.parse_args()
    history=Path(args.history);master=Path(args.master)
    staging=Path(args.staging);target=Path(args.target)
    if not history.is_dir() or not master.is_file():
        p.error("Missing local history folder or master universe file")
    if not 0<args.revision_threshold<1:
        p.error("Revision threshold must be between zero and one")
    if args.apply:
        apply(history,master,staging,target)
    else:
        stage(history,master,staging,args.lookback_days,args.revision_threshold)


if __name__=="__main__":
    main()
