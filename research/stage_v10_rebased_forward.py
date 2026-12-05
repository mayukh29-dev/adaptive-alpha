"""Audit a uniform price-scale rebase for a PROVISIONAL forward-only dataset.

The old history/ tree is never modified. All 108 tickers are downloaded again,
because even <0.5% adjustments in the previously "passed" 86 may create
artificial boundary jumps if historical closes are not scaled consistently.

Stage requires near-constant new/old ratios over >=10 sessions and does not
assume dividend/split causality. Promotion requires explicit acknowledgement
of unresolved corporate actions, and the output remains labelled PROVISIONAL.
This is not evidence that the historical price series are independently correct.
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
import tempfile
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .refresh_v10_history import (
        read_prices, normalize_vendor, sha256, symbols_from_master, write_csv
    )
    from .diagnose_v10_revisions import ratio_diagnostics
except ImportError:
    from refresh_v10_history import (
        read_prices, normalize_vendor, sha256, symbols_from_master, write_csv
    )
    from diagnose_v10_revisions import ratio_diagnostics


def align_history(old, vendor, ticker, max_residual_pct=0.05, max_factor_pct=5.0):
    info=ratio_diagnostics(old,vendor)
    if info["overlap_days"]<20:
        raise ValueError(f"{ticker}: fewer than 20 overlap sessions")
    if info["max_deviation_from_constant_factor_pct"]>max_residual_pct:
        raise ValueError(f"{ticker}: adjustment is not sufficiently uniform")
    factor=info["median_new_over_old_factor"]
    if not (np.isfinite(factor) and factor>0):
        raise ValueError(f"{ticker}: invalid factor")
    if abs((factor-1)*100)>max_factor_pct:
        raise ValueError(f"{ticker}: {factor:.6f} implies >{max_factor_pct:.2f}% adjustment; human review")
    # Exact split point: retain original rows, multiplied by a SINGLE audited
    # factor, then append only genuinely newer vendor rows.
    scaled=old*factor
    new=vendor.loc[vendor.index>old.index[-1]]
    if new.empty:
        raise ValueError(f"{ticker}: no new vendor sessions")
    result=pd.concat([scaled,new])
    if result.index.has_duplicates or not result.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: duplicate or unsorted combined history")
    if not np.isfinite(result.to_numpy()).all() or (result<=0).any():
        raise ValueError(f"{ticker}: invalid resulting adjusted closes")
    # A discontinuity at the splice is indistinguishable from a real single
    # session return without a separate corporate-action/source audit.
    boundary_return=float(new.iloc[0]/scaled.iloc[-1]-1)
    info.update({
        "ticker":ticker, "old_last_date":str(old.index[-1].date()),
        "new_last_date":str(result.index[-1].date()),
        "rebase_factor":factor,"new_sessions":len(new),
        "stitch_first_session_return_pct":boundary_return*100,
    })
    return result,info


def stage(history,master,destination,days,max_residual,max_factor):
    import yfinance as yf
    if destination.exists():
        raise FileExistsError(f"Existing stage {destination}; use new --staging")
    if days<60:raise ValueError("Use >=60 calendar days overlap lookback")
    tickers=symbols_from_master(master)
    destination.mkdir(parents=True)
    items=[]
    for idx,t in enumerate(tickers,1):
        record={"ticker":t,"status":"BLOCKED"}
        try:
            previous=read_prices(history/f"{t}.csv")
            start=(previous.index[-1]-pd.Timedelta(days=days)).date().isoformat()
            print(f"[{idx}/{len(tickers)}] {t} {start}",flush=True)
            source=yf.Ticker(t).history(start=start,interval="1d",
                auto_adjust=True,actions=False,repair=False,raise_errors=True)
            current=normalize_vendor(source,t)
            proposed,metrics=align_history(previous,current,t,max_residual,max_factor)
            write_csv(proposed,destination/f"{t}.csv")
            record.update(metrics)
            record.update({"status":"STAGED",
                           "original_sha256":sha256(history/f"{t}.csv"),
                           "candidate_sha256":sha256(destination/f"{t}.csv")})
        except Exception as exc:
            record["reason"]=str(exc)
            print(f"  BLOCKED {t}: {exc}",flush=True)
        items.append(record)
    ok=all(item["status"]=="STAGED" for item in items)
    spy_date=next((r.get("new_last_date") for r in items if r["ticker"]=="SPY"),None)
    if ok:
        mismatched=[r["ticker"] for r in items if r["new_last_date"]!=spy_date]
        if mismatched:
            ok=False
            items.append({"ticker":"__calendar__","status":"BLOCKED",
                          "reason":"Latest dates differ from SPY: "+",".join(mismatched)})
    manifest={
        "status":"REVIEW_REQUIRED" if ok else "BLOCKED",
        "dataset_status":"PROVISIONAL_CORPORATE_ACTIONS_UNVERIFIED",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "history_path":str(history.resolve()),
        "master_path":str(master.resolve()),
        "symbols_expected":len(tickers),
        "symbols_staged":sum(r["status"]=="STAGED" for r in items),
        "spy_last_date":spy_date,
        "max_constant_factor_residual_pct":max_residual,
        "max_absolute_factor_pct":max_factor,
        "items":items,
        "warnings":[
            "Adjustment ratios are consistent with a provider rebase, NOT independently verified corporate actions.",
            "Whole existing historical series are scaled by the ratio measured over the recent overlap; corporate-action correctness must be checked independently.",
            "No original history/ files changed and no preexisting snapshot may be recalculated.",
            "This output is only a PROVISIONAL forward research candidate; no validated return or trading claim.",
            "Review discontinuities at stitch dates, provider revisions, dividends/splits and delisted tickers.",
        ],
    }
    (destination/"manifest.json").write_text(
        json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"status":manifest["status"],"staged":manifest["symbols_staged"],
                      "expected":len(tickers),"spy_last_date":spy_date,
                      "manifest":str(destination/"manifest.json")},indent=2))
    return manifest


def promote(history,master,staging,target,acknowledge):
    if not acknowledge:
        raise ValueError("Promotion requires --acknowledge-provisional-data; "
                         "this does not certify price correctness.")
    manifest=json.loads((staging/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status")!="REVIEW_REQUIRED":
        raise ValueError("Staging incomplete. Do not promote.")
    if Path(manifest["history_path"]).resolve()!=history.resolve():
        raise ValueError("Source history path changed")
    if Path(manifest["master_path"]).resolve()!=master.resolve():
        raise ValueError("Master path changed")
    symbols=symbols_from_master(master)
    rows={r["ticker"]:r for r in manifest["items"]}
    if set(rows)!=set(symbols):
        raise ValueError("Unexpected symbol list")
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    for t in symbols:
        if rows[t]["status"]!="STAGED":
            raise ValueError(f"{t} not staged")
        if sha256(history/f"{t}.csv")!=rows[t]["original_sha256"]:
            raise ValueError(f"{t}: original CSV changed after stage")
        if sha256(staging/f"{t}.csv")!=rows[t]["candidate_sha256"]:
            raise ValueError(f"{t}: candidate CSV changed after stage")
        read_prices(staging/f"{t}.csv")
    temporary=Path(tempfile.mkdtemp(prefix="provisional_prices_",dir=target.parent.resolve()))
    try:
        for t in symbols:
            shutil.copy2(staging/f"{t}.csv",temporary/f"{t}.csv")
        shutil.copy2(staging/"manifest.json",temporary/"provisional_rebase_manifest.json")
        temporary.rename(target)
    except Exception:
        shutil.rmtree(temporary,ignore_errors=True)
        raise
    print(json.dumps({"status":"PROVISIONAL_HISTORY_CREATED",
                      "target":str(target.resolve()),
                      "original_history_untouched":str(history.resolve()),
                      "warning":"Corporate actions and adjusted prices are NOT independently verified."},indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--staging",default="v10_rebase_staging")
    p.add_argument("--target",default="forward_history_provisional")
    p.add_argument("--lookback-days",type=int,default=120)
    p.add_argument("--max-residual-pct",type=float,default=.05)
    p.add_argument("--max-factor-pct",type=float,default=5.)
    p.add_argument("--apply",action="store_true")
    p.add_argument("--acknowledge-provisional-data",action="store_true")
    args=p.parse_args()
    if not (0<args.max_residual_pct<1 and 0<args.max_factor_pct<=10):
        p.error("Invalid adjustment limits")
    history=Path(args.history);master=Path(args.master)
    if not history.is_dir() or not master.is_file():
        p.error("Missing original history or master")
    if args.apply:
        promote(history,master,Path(args.staging),Path(args.target),
                args.acknowledge_provisional_data)
    else:
        stage(history,master,Path(args.staging),args.lookback_days,
              args.max_residual_pct,args.max_factor_pct)


if __name__=="__main__":
    main()
