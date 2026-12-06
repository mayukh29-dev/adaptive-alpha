"""Read-only V10 NYSE monitoring with durable, write-once JSON reports.

Designed for a future Windows Task Scheduler invocation. Does NOT perform
automatic refresh, promotion, snapshot recording, or trading. Every invocation
checks that the frozen parent data still match their manifest, evaluates the
NYSE completed-session schedule, and records a unique timestamped report.
Return codes: 0=no new session, 3=new session needs refresh, 2=error.
A monitoring alert is not independent market data verification.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime,timezone
from pathlib import Path

try:
    from .refresh_v10_history import symbols_from_master
    from .v10_versioned_refresh import verify_parent
    from .v10_nyse_calendar import readiness
except ImportError:
    from refresh_v10_history import symbols_from_master
    from v10_versioned_refresh import verify_parent
    from v10_nyse_calendar import readiness

def evaluate(parent,master,now,calendar_readiness=readiness):
    if now.tzinfo is None:
        raise ValueError("Evaluation time must be timezone aware")
    tickers=symbols_from_master(master)
    manifest,record=verify_parent(parent,tickers)
    date=record.get("spy_last_date")
    if not date:
        raise ValueError("Manifest lacks last SPY session")
    result=calendar_readiness(now,date)
    status=result.get("status")
    if status not in ("NO_COMPLETED_NEW_SESSION","NEW_SESSION_DUE"):
        raise ValueError(f"Unexpected exchange-calendar status: {status}")
    return {
        "status":status,
        "mode":"READ_ONLY_NO_VENDOR_DOWNLOAD",
        "evaluated_utc":now.astimezone(timezone.utc).isoformat(),
        "parent_directory":str(parent.resolve()),
        "parent_manifest":str(manifest.resolve()),
        "symbols_verified":len(tickers),
        "calendar":result,
        "next_action":("Review and stage a NEW dataset version; do not overwrite parent"
                       if status=="NEW_SESSION_DUE" else
                       "No new completed NYSE session; keep parent unchanged"),
        "warning":"Schedule readiness and file hashes do not verify corporate actions or provider prices.",
    }

def unique_write(folder,report,now):
    folder.mkdir(parents=True,exist_ok=True)
    stamp=now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target=folder/f"v10_monitor_{stamp}.json"
    payload=json.dumps(report,indent=2,allow_nan=False)
    with target.open("x",encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return target

def run(parent,master,report_dir,now,calendar_readiness=readiness):
    try:
        result=evaluate(parent,master,now,calendar_readiness)
        status=result["status"]
        code=3 if status=="NEW_SESSION_DUE" else 0
    except Exception as exc:
        result={
            "status":"MONITOR_ERROR","mode":"READ_ONLY_NO_VENDOR_DOWNLOAD",
            "evaluated_utc":now.astimezone(timezone.utc).isoformat(),
            "error_type":type(exc).__name__,"error":str(exc),
            "next_action":"Investigate; refresh and recording must remain disabled.",
        }
        code=2
    report=unique_write(report_dir,result,now)
    result["report_path"]=str(report)
    return code,result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parent",default="forward_history_provisional")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--report-dir",default="v10_monitoring_logs")
    args=p.parse_args()
    code,result=run(Path(args.parent),Path(args.master),
                    Path(args.report_dir),datetime.now(timezone.utc))
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(code)

if __name__=="__main__":
    main()
