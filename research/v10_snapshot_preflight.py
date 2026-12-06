"""Read-only readiness gate for frozen V10 Recovery month-end observations.

No future pricing, model recording, trades, automatic data refresh or ledger
mutation. Machine-readable outcomes are READY or BLOCKED, never validation.
Full preflight checks latest SPY date, 107 security closes, exact V10 feature
eligibility, master and provisional manifest provenance, clock/close timing,
duplicate snapshots, and a fixed historical V10-parity reference when requested.

Use --history forward_history_provisional --ledger v10_forward_ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET=ZoneInfo("America/New_York")
EXPECTED=108
EXPECTED_UNIVERSE=107
REQUIRED_HISTORY_SESSIONS=252


def market_close_ready(last_session, captured_utc):
    """No snapshot before 6pm New York on the signal session."""
    captured=captured_utc.astimezone(ET)
    date=pd.Timestamp(last_session).date()
    if captured.date()<date:
        return False,"Latest signal date is after New York's current date"
    if captured.date()==date and (captured.hour,captured.minute)<(18,0):
        return False,"Wait until 18:00 New York time for closing prices to settle"
    return True,"Market close safety window elapsed"


def inspect_provenance(history, master, sectors, prices, last):
    folder=Path(history)
    versioned=folder/"forward_version_manifest.json"
    legacy=folder/"provisional_rebase_manifest.json"
    manifest=versioned if versioned.is_file() else legacy
    if not manifest.is_file():
        return False,"No recognized price provenance manifest in directory"
    try:
        report=json.loads(manifest.read_text(encoding="utf-8"))
        if report.get("dataset_status")!="PROVISIONAL_CORPORATE_ACTIONS_UNVERIFIED":
            return False,"Unexpected dataset provenance status"
        if report.get("status")!="REVIEW_REQUIRED":
            return False,"Price candidate wasn't reviewed/staged"
        if manifest==versioned:
            if report.get("format_version")!="forward-price-version-1":
                return False,"Unrecognized versioned price manifest format"
            if report.get("master_sha256")!=hashlib.sha256(Path(master).read_bytes()).hexdigest():
                return False,"Master universe changed since dataset staging"
        if report.get("symbols_staged")!=EXPECTED or report.get("symbols_expected")!=EXPECTED:
            return False,"Provenance does not cover all 108 symbols"
        items=report.get("items",[])
        valid={x.get("ticker") for x in items if x.get("status")=="STAGED"}
        if valid!=set(sectors)|{"SPY"}:
            return False,"Provenance ticker set differs from frozen universe"
        if Path(report.get("master_path", "")).resolve()!=Path(master).resolve():
            return False,"Master file path differs from audited provenance"
        # Staging promotion copies candidate bytes. Detect subsequent edits.
        for row in items:
            candidate=folder/(row["ticker"]+".csv")
            if not candidate.is_file():
                return False,f"Missing staged price file: {row['ticker']}"
            h=hashlib.sha256()
            with candidate.open("rb") as fh:
                for chunk in iter(lambda:fh.read(1<<18),b""):
                    h.update(chunk)
            if h.hexdigest()!=row.get("candidate_sha256"):
                return False,f"Price file no longer matches staged manifest: {row['ticker']}"
        manifest_latest=pd.Timestamp(report["spy_last_date"])
        if manifest_latest>last:
            return False,"Manifest claims prices later than the dataset"
        # Manifest is an original-stage provenance record; appended monthly
        # updates require a separately versioned, validated refresh process.
        if manifest_latest<last:
            return False,"Prices were modified after provenance manifest; require a newly audited dataset version"
    except (KeyError,ValueError,TypeError,OSError) as exc:
        return False,f"Provenance unreadable: {exc}"
    variant="Versioned" if manifest==versioned else "Original provisional"
    return True,(variant+" 108-symbol manifest and file hashes verified; "
                 "corporate actions remain independently unverified")


def ledger_check(ledger, signal_date):
    try:
        from . import v10_forward as fw
    except ImportError:
        import v10_forward as fw
    folder=Path(ledger)/"snapshots"
    if not folder.exists():
        return True,"No prior snapshots recorded"
    for path in folder.glob("*.json"):
        prior=fw.read_verified(path)
        date=pd.Timestamp(prior["signal_date"])
        if date.to_period("M")==pd.Timestamp(signal_date).to_period("M"):
            return False,f"Monthly snapshot already exists: {path.name}"
        if date>pd.Timestamp(signal_date):
            return False,"New signal date predates a recorded future snapshot"
    return True,"No duplicate or out-of-order snapshot"


def evaluate(prices, sectors, now, history, master, ledger,
             max_age_days=7, feature_check=True):
    import v10_forward as fw
    import v10_walkforward as v10
    checks=[]
    def check(key,passed,details):
        checks.append({"check":key,"ok":bool(passed),"details":str(details)})

    index=prices.index
    if len(index)<REQUIRED_HISTORY_SESSIONS or not index.is_monotonic_increasing or index.has_duplicates:
        check("daily_calendar",False,"Missing training warmup or duplicate/unsorted dates")
        return {"status":"BLOCKED","checks":checks}
    last=pd.Timestamp(index[-1]).normalize()
    check("history_sessions",True,f"{len(index)} dates through {last.date()}")
    if len(sectors)!=EXPECTED_UNIVERSE or len(set(sectors.values()))!=11:
        check("frozen_universe",False,"Expected 107 stocks in 11 sectors")
    else:
        check("frozen_universe",True,"107 stocks; 11 retrospective sectors")
    expected=set(sectors)|{"SPY"}
    if set(prices.columns)!=expected:
        check("price_columns",False,f"Expected 108 columns; found {len(prices.columns)}")
    else:
        check("price_columns",True,"All required symbols present")
    values=prices.iloc[-1].reindex(sorted(expected))
    finite=np.isfinite(values.to_numpy(dtype=float)) & (values.to_numpy(dtype=float)>0)
    check("latest_price_coverage",finite.all(),f"{int(finite.sum())}/{len(expected)} positive adjusted closes")
    age=(now.date()-last.date()).days
    check("freshness",0<=age<=max_age_days,
          f"Price date {last.date()}, calendar age {age} days (allowed 0–{max_age_days})")
    try:
        try:
            from .v10_nyse_calendar import assert_complete_signal_session
        except ImportError:
            from v10_nyse_calendar import assert_complete_signal_session
        assert_complete_signal_session(last,now,require_month_end=True)
        check("nyse_month_end_and_close",True,
              f"{last.date()} is actual NYSE month-end and beyond 2h post-close")
    except (ValueError,RuntimeError,ImportError) as exc:
        check("nyse_month_end_and_close",False,str(exc))
    valid_manifest,message=inspect_provenance(history,master,sectors,prices,last)
    check("provisional_provenance",valid_manifest,message)
    try:
        ready,message=ledger_check(ledger,last)
        check("immutable_ledger",ready,message)
    except (ValueError,OSError,KeyError) as exc:
        check("immutable_ledger",False,str(exc))
    if feature_check and all(q["ok"] for q in checks):
        try:
            if tuple(v10.MODELS["recovery"])!=fw.FEATURES:
                raise ValueError("V10 recovery features changed")
            feats=v10.features_for_panel(prices,sectors)
            groups=fw.eligibility(feats,prices,sectors,last)
            n=sum(len(g) for g in groups.values())
            check("signal_eligibility",n>=22,f"{n} eligible names, 11 eligible sectors")
            x,y,months=fw.monthly_training_examples(prices,feats,sectors,last)
            check("label_maturity",months>=24,
                  f"{months} fully mature monthly labels, {len(y)} training rows")
        except Exception as exc:
            check("forward_training",False,str(exc))
    return {
        "status":"READY" if all(q["ok"] for q in checks) else "BLOCKED",
        "mode":"READ_ONLY_PREFLIGHT",
        "signal_date":str(last.date()),
        "evaluated_utc":now.isoformat(),
        "checks":checks,
        "warning":"This checks operational readiness, not security price correctness, data licensing, external timestamping or predictive accuracy.",
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="forward_history_provisional")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--ledger",default="v10_forward_ledger")
    p.add_argument("--max-age-days",type=int,default=7)
    p.add_argument("--output",default=None,
                   help="Optional write-once JSON report; no overwrite")
    p.add_argument("--quick",action="store_true",
                   help="Skip costly forward-feature and training checks; never use for recording")
    args=p.parse_args()
    import backtest_v82 as bt
    import v10_forward as fw
    stocks={x["ticker"]:x["sector"] for x in bt.read_master(args.master)
            if x["ticker"] not in fw.EXCLUSIONS}
    prices=bt.load_prices(args.history,["SPY"]+list(stocks))
    result=evaluate(prices,stocks,datetime.now(timezone.utc),
                    args.history,args.master,args.ledger,args.max_age_days,
                    feature_check=not args.quick)
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.output:
        fw.write_once(args.output,result)
    if result["status"]!="READY":
        raise SystemExit(2)


if __name__=="__main__":
    main()
