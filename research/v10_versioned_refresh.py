"""Non-destructive, versioned V10 forward adjusted-close refresh.

'stage' downloads every symbol, compares a recent overlap, and writes a
separate candidate folder plus hashes. 'promote' copies a fully reviewed
candidate to a NEW immutable version directory. Neither command rewrites an
earlier dataset or ledger. No unattended scheduling or execution.

Adjusted-price scale reconciliation is only a numerical diagnostic, NOT
independent dividend/split verification. Stop and investigate flagged actions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .refresh_v10_history import read_prices, write_csv, normalize_vendor, sha256, symbols_from_master
    from .stage_v10_rebased_forward import align_history
except ImportError:
    from refresh_v10_history import read_prices, write_csv, normalize_vendor, sha256, symbols_from_master
    from stage_v10_rebased_forward import align_history

MANIFEST_NAME="forward_version_manifest.json"
PROVENANCE_STATUS="PROVISIONAL_CORPORATE_ACTIONS_UNVERIFIED"
FORMAT_VERSION="forward-price-version-1"
REPORT_STATUS="REVIEW_REQUIRED"


def verify_parent(parent, tickers):
    """Verify all parent files against their originally recorded checksums."""
    prev=parent/MANIFEST_NAME
    legacy=parent/"provisional_rebase_manifest.json"
    if prev.is_file():
        manifest_path=prev
        record=json.loads(prev.read_text(encoding="utf-8"))
        if record.get("format_version")!=FORMAT_VERSION or record.get("status")!=REPORT_STATUS:
            raise ValueError("Unrecognized or blocked parent price-version manifest")
        field="candidate_sha256"
    elif legacy.is_file():
        manifest_path=legacy
        record=json.loads(legacy.read_text(encoding="utf-8"))
        if record.get("status")!=REPORT_STATUS:
            raise ValueError("Parent provisional price manifest not reviewed")
        field="candidate_sha256"
    else:
        raise ValueError("Parent has no recognized original or versioned manifest")
    if record.get("dataset_status")!=PROVENANCE_STATUS:
        raise ValueError("Parent price provenance is not labeled provisional")
    rows=record.get("items",[])
    if len(rows)!=len(tickers) or set(x.get("ticker") for x in rows)!=set(tickers):
        raise ValueError("Parent manifest ticker mismatch")
    for item in rows:
        ticker=item["ticker"]
        if item.get("status")!="STAGED":
            raise ValueError(f"Parent ticker {ticker} not staged")
        filename=parent/f"{ticker}.csv"
        if not filename.is_file() or sha256(filename)!=item.get(field):
            raise ValueError(f"Parent file changed since auditing: {ticker}")
    return manifest_path,record


def validate_candidate(parent, vendor, ticker, max_residual_pct, max_factor_pct):
    prior=read_prices(parent/f"{ticker}.csv")
    proposed,metrics=align_history(prior,vendor,ticker,max_residual_pct,max_factor_pct)
    if proposed.index[-1]<=prior.index[-1]:
        raise ValueError(f"{ticker}: no genuinely newer session")
    # Calendar gaps must be reviewed separately. Current live data may have holidays.
    metrics["parent_date"]=str(prior.index[-1].date())
    metrics["candidate_date"]=str(proposed.index[-1].date())
    return proposed,metrics


def probe_new_spy_session(parent, days, now, vendor_fetch=None):
    """Read-only one-symbol probe; refuse expensive refresh if no new SPY day.

    A weekday is not assumed to be an open US market session. The vendor must
    actually supply an additional completed SPY daily close.
    """
    previous=read_prices(Path(parent)/"SPY.csv")
    start=(previous.index[-1]-pd.Timedelta(days=days)).date().isoformat()
    if vendor_fetch is None:
        import yfinance as yf
        def vendor_fetch(ticker, start):
            return yf.Ticker(ticker).history(
                start=start, interval="1d", auto_adjust=True,
                actions=False, repair=False)
    raw=vendor_fetch("SPY",start)
    current=normalize_vendor(raw,"SPY")
    last=current.index[-1]
    if last.date()>now.date():
        raise ValueError("SPY provider returned future-dated observations")
    if last<=previous.index[-1]:
        return {
            "status":"NO_NEW_MARKET_SESSION",
            "parent_spy_date":str(previous.index[-1].date()),
            "provider_spy_date":str(last.date()),
            "message":"No completed new SPY session; dataset and staging left unchanged.",
        }
    return {
        "status":"NEW_MARKET_SESSION_AVAILABLE",
        "parent_spy_date":str(previous.index[-1].date()),
        "provider_spy_date":str(last.date()),
    }


def stage(parent, master, staging, days=120, max_residual_pct=.05,
          max_factor_pct=5., now=None):
    import yfinance as yf
    if staging.exists():
        raise FileExistsError(f"{staging} already exists; never overwrite a stage")
    if not 60<=days<=365:
        raise ValueError("Lookback must be 60–365 calendar days")
    symbols=symbols_from_master(master)
    parent_manifest,prior_record=verify_parent(parent,symbols)
    now=now or datetime.now(timezone.utc)
    # Exchange calendar gate precedes all provider traffic.
    try:
        from .v10_nyse_calendar import readiness
    except ImportError:
        from v10_nyse_calendar import readiness
    old_spy=read_prices(parent/"SPY.csv").index[-1]
    calendar=readiness(now,str(old_spy.date()))
    if calendar["status"]=="NO_COMPLETED_NEW_SESSION":
        print(json.dumps(calendar,indent=2))
        return calendar
    probe=probe_new_spy_session(parent,days,now)
    if probe["status"]=="NO_NEW_MARKET_SESSION":
        print(json.dumps(probe,indent=2))
        return probe
    completed_cutoff=pd.Timestamp(calendar["latest_completed_session"])
    provider_spy=pd.Timestamp(probe["provider_spy_date"])
    if provider_spy>completed_cutoff:
        raise ValueError(
            f"SPY vendor includes {provider_spy.date()} before the NYSE "
            f"post-close settlement window; latest completed {completed_cutoff.date()}")
    print(json.dumps(probe,indent=2),flush=True)
    staging.mkdir(parents=True)
    records=[]
    for idx,ticker in enumerate(symbols,1):
        row={"ticker":ticker,"status":"BLOCKED"}
        try:
            previous=read_prices(parent/f"{ticker}.csv")
            start=(previous.index[-1]-pd.Timedelta(days=days)).date().isoformat()
            print(f"[{idx}/{len(symbols)}] {ticker}: vendor from {start}",flush=True)
            raw=yf.Ticker(ticker).history(start=start,interval="1d",
                auto_adjust=True,actions=False,repair=False)
            fresh=normalize_vendor(raw,ticker)
            if fresh.index[-1]>completed_cutoff:
                raise ValueError(f"{ticker}: vendor supplied incomplete-session observation "
                                 f"{fresh.index[-1].date()}; completed cutoff {completed_cutoff.date()}")
            if fresh.index.max().date()>now.date():
                raise ValueError("Vendor contains a future-dated price")
            combined,metrics=validate_candidate(parent,fresh,ticker,
                                                 max_residual_pct,max_factor_pct)
            write_csv(combined,staging/f"{ticker}.csv")
            row.update(metrics)
            row.update({
                "status":"STAGED",
                "parent_sha256":sha256(parent/f"{ticker}.csv"),
                "candidate_sha256":sha256(staging/f"{ticker}.csv"),
            })
        except Exception as exc:
            row["reason"]=str(exc)
            print(f"  BLOCKED {ticker}: {exc}",flush=True)
        records.append(row)
    ready=all(row["status"]=="STAGED" for row in records)
    spy_last=next((row.get("candidate_date") for row in records if row["ticker"]=="SPY"),None)
    if ready:
        mismatched=[row["ticker"] for row in records if row["candidate_date"]!=spy_last]
        if mismatched:
            records.append({"ticker":"__calendar__","status":"BLOCKED",
                            "reason":"Latest date differs from SPY: "+", ".join(mismatched)})
            ready=False
    result={
        "format_version":FORMAT_VERSION,
        "status":REPORT_STATUS if ready else "BLOCKED",
        "dataset_status":PROVENANCE_STATUS,
        "generated_utc":now.isoformat(),
        "parent_directory":str(parent.resolve()),
        "parent_manifest_sha256":sha256(parent_manifest),
        "master_path":str(master.resolve()),
        "master_sha256":sha256(master),
        "provider":"Yahoo Finance / yfinance, auto_adjust=True, repair=False",
        "symbols_expected":len(symbols),
        "symbols_staged":sum(row["status"]=="STAGED" for row in records),
        "spy_last_date":spy_last,
        "max_residual_pct":max_residual_pct,
        "max_factor_pct":max_factor_pct,
        "items":records,
        "warnings":[
            "This is a new provider adjusted-price vintage; corporate actions are NOT independently verified.",
            "Uniform factor across overlap cannot certify dividend/split adjustments.",
            "Original history, parent dataset, and existing forward snapshots stay unchanged.",
            "Do not promote without human review of revision factors and boundary returns.",
            "No automatic month-end recording, trading, or third-party trusted timestamp.",
        ],
    }
    (staging/MANIFEST_NAME).write_text(
        json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"status":result["status"],
                      "symbols_staged":result["symbols_staged"],
                      "symbols_expected":len(symbols),
                      "spy_last_date":spy_last,
                      "manifest":str(staging/MANIFEST_NAME)},indent=2))
    return result


def promote(parent, master, staging, target, reviewed):
    if not reviewed:
        raise ValueError("Require --reviewed-corporate-actions acknowledgement; "
                         "this never certifies independent market-data quality")
    if target.exists():
        raise FileExistsError(f"{target} exists; refusing to overwrite version")
    manifest_file=staging/MANIFEST_NAME
    manifest=json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("format_version")!=FORMAT_VERSION or manifest.get("status")!=REPORT_STATUS:
        raise ValueError("Stage is blocked or unrecognized")
    symbols=symbols_from_master(master)
    if manifest.get("symbols_staged")!=len(symbols) or manifest.get("symbols_expected")!=len(symbols):
        raise ValueError("Not all symbols staged")
    parent_manifest,_=verify_parent(parent,symbols)
    if (Path(manifest["parent_directory"]).resolve()!=parent.resolve() or
        manifest["parent_manifest_sha256"]!=sha256(parent_manifest)):
        raise ValueError("Parent dataset changed after staging")
    if (Path(manifest["master_path"]).resolve()!=master.resolve() or
        manifest.get("master_sha256")!=sha256(master)):
        raise ValueError("Master changed after staging")
    rows=manifest.get("items",[])
    if len(rows)!=len(symbols) or set(r.get("ticker") for r in rows)!=set(symbols):
        raise ValueError("Unexpected staging symbol list")
    for row in rows:
        ticker=row["ticker"]
        if (row.get("status")!="STAGED" or
            sha256(parent/f"{ticker}.csv")!=row.get("parent_sha256") or
            sha256(staging/f"{ticker}.csv")!=row.get("candidate_sha256")):
            raise ValueError(f"{ticker}: changed or unverified price file")
        series=read_prices(staging/f"{ticker}.csv")
        if str(series.index[-1].date())!=manifest["spy_last_date"]:
            raise ValueError(f"{ticker}: not aligned to SPY date")
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix="v10_version_staging_",dir=target.parent))
    try:
        for ticker in symbols:
            shutil.copy2(staging/f"{ticker}.csv",temp/f"{ticker}.csv")
        shutil.copy2(manifest_file,temp/MANIFEST_NAME)
        temp.rename(target)
    except Exception:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    print(json.dumps({"status":"VERSIONED_PROVISIONAL_DATASET_CREATED",
                      "new_directory":str(target.resolve()),
                      "original_parent_unchanged":str(parent.resolve()),
                      "dataset_date":manifest["spy_last_date"],
                      "note":"Independent corporate-action verification remains outstanding."},
                     indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("verify","stage","promote"))
    p.add_argument("--parent",default="forward_history_provisional")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--staging",default="v10_forward_refresh_stage_01")
    p.add_argument("--target",default="forward_history_versions/v10_2026_12_candidate_01")
    p.add_argument("--lookback-days",type=int,default=120)
    p.add_argument("--max-residual-pct",type=float,default=.05)
    p.add_argument("--max-factor-pct",type=float,default=5.)
    p.add_argument("--reviewed-corporate-actions",action="store_true")
    a=p.parse_args()
    if not 0<a.max_residual_pct<1 or not 0<a.max_factor_pct<=10:
        p.error("Invalid threshold")
    parent=Path(a.parent);master=Path(a.master);staging=Path(a.staging)
    if not parent.is_dir() or not master.is_file():
        p.error("Missing parent dataset or master")
    if a.command=="verify":
        symbols=symbols_from_master(master)
        path,record=verify_parent(parent,symbols)
        print(json.dumps({"status":"PARENT_INTEGRITY_VERIFIED",
                          "symbols_verified":len(symbols),
                          "last_spy_date":record.get("spy_last_date"),
                          "manifest":str(path),
                          "manifest_sha256":sha256(path),
                          "warning":"Hash verification is not independent market-data verification."},
                         indent=2))
    elif a.command=="stage":
        stage(parent,master,staging,a.lookback_days,
              a.max_residual_pct,a.max_factor_pct)
    else:
        promote(parent,master,staging,Path(a.target),
                a.reviewed_corporate_actions)

if __name__=="__main__":
    main()
