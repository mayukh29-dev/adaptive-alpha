"""Frozen V10 Recovery forward-observation protocol (research only).

Modes:
  snapshot -- creates once-per-month immutable, hash-verified ranked signals
  settle   -- writes separate outcomes ONLY after 21 trading sessions
  report   -- summarizes verified, matured outcomes; no trading CAGR claim

This is a local paper *forecast* ledger, not executable portfolio results.
Requires locally stored V10 adjusted close data and backtest_v82.py,
v10_walkforward.py and signals.py in the same local working directory.

No model parameter changes, no historical 'forward' backfills, no overwrites.
A hash is tamper-evident against accidental edits, not an external timestamp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL_VERSION = "v10-recovery-forward-1.0"
STRATEGY = "recovery"
WINDOW_MONTHS = 60
ALPHA = 50.0
MIN_TRAINING_MONTHS = 24
HORIZON = 21
TOP_PER_SECTOR = 2
COST_BPS_REFERENCE = 25.0
EXCLUSIONS = ("CHRD", "NCMI", "NWE")
FEATURES = (
    "recovery", "drawdown_126", "rebound_126", "distance_high_126",
    "return_21", "vol_63", "recovery_sector_pct",
)


def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_once(path, record):
    """Never overwrite snapshot/outcome records. Atomic exclusive file creation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload["record_hash"] = digest(record)
    with open(dest, "xb") as out:
        out.write(json.dumps(payload, indent=2, allow_nan=False).encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())
    return payload


def read_verified(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("Ledger record must be an object")
    expected = record.pop("record_hash", None)
    if not expected or digest(record) != expected:
        raise ValueError(f"Invalid or missing hash in {path}")
    record["record_hash"] = expected
    return record


def assert_recent_asof(prices, captured_utc, max_age_days=7):
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Historical panel must have DatetimeIndex")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Historical session dates must be unique and sorted")
    last = pd.Timestamp(prices.index[-1])
    if last.tzinfo is not None:
        last = last.tz_convert(None)
    if last.date() > captured_utc.date():
        raise ValueError("Latest adjusted-price date lies after recording time")
    age = (captured_utc.date() - last.date()).days
    if age > max_age_days:
        raise ValueError(f"Last price {last.date()} is {age} days old. "
                         "Refresh the local price panel before forward observation.")
    return last


def assert_month_end_signal(last):
    """Refuse early-month snapshots masquerading as monthly V10 rebalance.

    Business-month-end is a conservative approximation; exchange holidays
    falling on the final business day need a separately reviewed calendar.
    """
    day=pd.Timestamp(last).normalize()
    expected=day+pd.offsets.BMonthEnd(0)
    if day!=expected:
        raise ValueError(
            f"{day.date()} is not a business-month-end session "
            f"(expected {expected.date()}); no midmonth V10 snapshot. "
            "At exchange holidays, review the calendar rather than backdating.")
    return day


def eligibility(features, prices, sectors, date):
    """Use same complete-feature gating as V10 walk-forward. No later prices."""
    import v10_walkforward as v10
    union=set(sum(v10.MODELS.values(), []) + list(v10.BASELINES.values()))
    current=prices.loc[date]
    groups={s: [] for s in sorted(set(sectors.values()))}
    for ticker, sector in sectors.items():
        p=float(current[ticker])
        if not np.isfinite(p) or p<=0:
            continue
        vals={f:float(features[f].at[date,ticker]) for f in union}
        if not all(np.isfinite(x) for x in vals.values()):
            continue
        groups[sector].append((ticker, vals))
    counts={sec:len(stocks) for sec,stocks in groups.items()}
    if len(counts)!=11 or min(counts.values(),default=0)<TOP_PER_SECTOR:
        raise ValueError(f"Insufficient V10 eligible securities by sector: {counts}")
    return groups


def monthly_training_examples(prices, features, sectors, asof):
    """Rolling 60-month monthly-label panel; all labels mature by asof."""
    import v10_walkforward as v10
    dates=[d for d in v10.bt.month_end_signal_dates(prices.index)
           if d >= prices.index[v10.WARMUP] and d < asof]
    begin=asof-pd.DateOffset(months=WINDOW_MONTHS)
    examples=[]
    months=set()
    for date in dates:
        if date<begin:
            continue
        idx=prices.index.get_loc(date)
        if idx+HORIZON>=len(prices.index):
            continue
        maturity=prices.index[idx+HORIZON]
        if maturity>asof:
            continue
        groups=eligibility(features, prices, sectors, date)
        bench0=float(prices.at[date,"SPY"])
        bench1=float(prices.at[maturity,"SPY"])
        if not all(np.isfinite(v) and v>0 for v in (bench0,bench1)):
            raise ValueError(f"SPY missing label price at {date.date()}")
        for stocks in groups.values():
            for ticker, vals in stocks:
                close1=float(prices.at[maturity,ticker])
                if not np.isfinite(close1) or close1<=0:
                    raise ValueError(f"{ticker}: future label unavailable after {date.date()}; audit")
                actual=close1/float(prices.at[date,ticker])-bench1/bench0
                examples.append(([vals[f] for f in FEATURES],float(actual)))
        months.add(date)
    if len(months)<MIN_TRAINING_MONTHS or len(examples)<50:
        raise ValueError(f"Insufficient mature training months: {len(months)}")
    return np.asarray([x for x,_ in examples]), np.asarray([y for _,y in examples]), len(months)


def snapshot_data(prices, sectors, captured_utc, master_path, code_paths):
    import v10_walkforward as v10
    last=assert_recent_asof(prices,captured_utc)
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Expected frozen 107-stock V10 universe in 11 sectors")
    if tuple(v10.MODELS[STRATEGY])!=FEATURES:
        raise ValueError("Recovery model features have changed; frozen protocol mismatch")
    # Use only observations as of latest signal date even if caller supplied more.
    panel=prices.loc[:last]
    features=v10.features_for_panel(panel,sectors)
    x,y,training_months=monthly_training_examples(panel,features,sectors,last)
    params=v10.model_fit(x,y,alpha=ALPHA)
    grouped=eligibility(features,panel,sectors,last)
    rows=[]
    for sector,stocks in grouped.items():
        matrix=np.asarray([[vals[f] for f in FEATURES] for _,vals in stocks],dtype=float)
        predictions=v10.model_predict(params,matrix)
        for (ticker,vals),p in zip(stocks,predictions):
            rows.append({
                "ticker":ticker,"sector":sector,"predicted_excess_21d":float(p),
                "simple_recovery_score":float(vals["recovery"]),
                "signal_adjusted_close":float(panel.at[last,ticker]),
            })
    # Independent ranking for ML and simple rule; no future prices.
    selected=set()
    simple_selected=set()
    for sector in sorted(grouped):
        r=[q for q in rows if q["sector"]==sector]
        selected.update(q["ticker"] for q in sorted(
            r,key=lambda q:(-q["predicted_excess_21d"],q["ticker"]))[:TOP_PER_SECTOR])
        simple_selected.update(q["ticker"] for q in sorted(
            r,key=lambda q:(-q["simple_recovery_score"],q["ticker"]))[:TOP_PER_SECTOR])
    for row in rows:
        row["ml_selected"]=row["ticker"] in selected
        row["simple_selected"]=row["ticker"] in simple_selected
    return {
        "protocol_version":PROTOCOL_VERSION,"status":"FROZEN_FORWARD_OBSERVATION",
        "recorded_utc":captured_utc.isoformat(),"signal_date":str(last.date()),
        "model":"recovery_ridge_rolling60","alpha":ALPHA,
        "training_window_months":WINDOW_MONTHS,"mature_training_months":training_months,
        "label_horizon_sessions":HORIZON,"top_per_sector":TOP_PER_SECTOR,
        "reference_cost_bps":COST_BPS_REFERENCE,
        "universe_size":len(sectors),"signal_eligible":len(rows),
        "exclude_tickers":list(EXCLUSIONS),
        "master_sha256":file_sha256(master_path),
        "source_code_sha256":{name:file_sha256(path) for name,path in code_paths.items()},
        "signal_version":v10.sig.SIGNAL_VERSION,
        "spy_signal_adjusted_close":float(panel.at[last,"SPY"]),
        "coefficients":{
            "feature_names":list(FEATURES),
            "mean":np.asarray(params[0]).tolist(),
            "std":np.asarray(params[1]).tolist(),
            "weights":np.asarray(params[2]).tolist(),
            "intercept":float(params[3]),
        },
        "rows":sorted(rows,key=lambda q:(q["sector"],q["ticker"])),
        "warnings":[
            "Forward observation is NOT a filled trade: local adjusted-close data are lagged",
            "Universe and sectors are retrospectively selected and are NOT point-in-time certified",
            "No claim that previously inspected 2023+ results are untouched",
            "Snapshot stored locally; hash is not independent external timestamp evidence",
            "Never relabel these signals as returns until 21 sessions later",
        ],
    }


def settle_record(snapshot, prices, recorded_utc):
    signal=pd.Timestamp(snapshot["signal_date"])
    if snapshot.get("protocol_version")!=PROTOCOL_VERSION:
        raise ValueError("Unexpected protocol version")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Invalid daily price calendar")
    if signal not in prices.index:
        raise ValueError("Original signal date missing from market calendar")
    at=prices.index.get_loc(signal)
    if at+HORIZON>=len(prices):
        raise ValueError("21 complete trading sessions have not elapsed in the price dataset")
    maturity=prices.index[at+HORIZON]
    if pd.Timestamp(maturity).date()>=recorded_utc.date():
        raise ValueError("Outcome maturity date must be before today's recording date")
    spy0=float(snapshot["spy_signal_adjusted_close"])
    spy1=float(prices.at[maturity,"SPY"])
    if not np.isfinite(spy1) or spy1<=0 or spy0<=0:
        raise ValueError("Unavailable benchmark maturity price")
    realized_spy=spy1/spy0-1
    results=[]
    for row in snapshot["rows"]:
        ticker=row["ticker"]
        p0=float(row["signal_adjusted_close"])
        p1=float(prices.at[maturity,ticker])
        if not np.isfinite(p1) or p1<=0 or p0<=0:
            raise ValueError(f"Missing terminal adjusted close for {ticker}; manual delisting audit required")
        actual=p1/p0-1-realized_spy
        results.append({
            "ticker":ticker,"sector":row["sector"],
            "predicted_excess_21d":row["predicted_excess_21d"],
            "realized_excess_21d":float(actual),
            "ml_selected":row["ml_selected"],
            "simple_selected":row["simple_selected"],
        })
    return {
        "protocol_version":PROTOCOL_VERSION,"status":"MATURED_OBSERVATION",
        "source_snapshot_hash":snapshot["record_hash"],
        "signal_date":snapshot["signal_date"],"maturity_date":str(maturity.date()),
        "recorded_utc":recorded_utc.isoformat(),
        "spy_realized_21d":float(realized_spy),
        "rows":results,
        "warnings":["Paper signal accuracy only, not tradable P&L or audited return",
                    "Outcomes use vendor adjusted-close data, still subject to revisions",
                    "Cannot infer predictive significance from a few overlapping observations"],
    }


def summarize_outcomes(snapshots_dir, outcomes_dir):
    items=[]
    for path in sorted(Path(outcomes_dir).glob("*.json")):
        outcome=read_verified(path)
        original=Path(snapshots_dir)/(outcome["signal_date"]+".json")
        snap=read_verified(original)
        if outcome["source_snapshot_hash"]!=snap["record_hash"]:
            raise ValueError(f"Outcome source hash mismatch: {path}")
        frame=pd.DataFrame(outcome["rows"])
        if len(frame)<10 or not {"predicted_excess_21d","realized_excess_21d",
                                 "ml_selected","simple_selected"}.issubset(frame.columns):
            raise ValueError(f"Invalid outcome shape: {path}")
        ic=frame.predicted_excess_21d.rank().corr(frame.realized_excess_21d.rank())
        items.append({
            "signal_date":outcome["signal_date"],
            "maturity_date":outcome["maturity_date"],
            "n_stocks":len(frame),
            "rank_ic":float(ic) if np.isfinite(ic) else None,
            "forecast_mae_pp":float((frame.predicted_excess_21d-
                                      frame.realized_excess_21d).abs().mean()*100),
            "zero_forecast_mae_pp":float(frame.realized_excess_21d.abs().mean()*100),
            "ml_selected_mean_excess_pp":float(frame.loc[frame.ml_selected,
                                                        "realized_excess_21d"].mean()*100),
            "simple_selected_mean_excess_pp":float(frame.loc[frame.simple_selected,
                                                            "realized_excess_21d"].mean()*100),
        })
    return {
        "status":"FORWARD_OBSERVATION_ONLY",
        "matured_signal_dates":len(items),
        "observations":items,
        "note":"Selection mean returns are not an implementable portfolio return; no execution or cost model is applied.",
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("snapshot","settle","report"))
    parser.add_argument("--master",default="data/master_110.csv")
    parser.add_argument("--history",default="history")
    parser.add_argument("--ledger",default="v10_forward_ledger")
    parser.add_argument("--max-age-days",type=int,default=7)
    parser.add_argument("--report-file",default=None,
                        help="Optional JSON destination for report (no overwrite)")
    args=parser.parse_args()
    directory=Path(args.ledger)
    captured=datetime.now(timezone.utc)
    if args.command=="report":
        results=summarize_outcomes(directory/"snapshots",directory/"outcomes")
        if args.report_file:
            write_once(args.report_file,results)
        print(json.dumps(results,indent=2,allow_nan=False))
        return
    import backtest_v82 as bt
    import v10_walkforward as v10
    master=bt.read_master(args.master)
    sectors={item["ticker"]:item["sector"] for item in master
             if item["ticker"] not in EXCLUSIONS}
    prices=bt.load_prices(args.history,["SPY"]+list(sectors))
    if args.command=="snapshot":
        # Never permit retrospective creation of apparent forward forecasts.
        last=assert_recent_asof(prices,captured,args.max_age_days)
        # The direct snapshot CLI must not bypass the same exchange calendar
        # and 2-hour after-close gate used by the operational preflight.
        try:
            from research.v10_nyse_calendar import assert_complete_signal_session
        except ImportError:
            from v10_nyse_calendar import assert_complete_signal_session
        assert_complete_signal_session(last,captured,require_month_end=True)
        dest=directory/"snapshots"/f"{last.date()}.json"
        if dest.exists():
            raise FileExistsError(f"Snapshot already exists: {dest}")
        if (directory/"snapshots").exists():
            for prior in (directory/"snapshots").glob("*.json"):
                snap=read_verified(prior)
                if pd.Timestamp(snap["signal_date"]).to_period("M")==last.to_period("M"):
                    raise ValueError(f"Monthly snapshot already recorded: {prior}")
                if pd.Timestamp(snap["signal_date"])>last:
                    raise ValueError("Refusing out-of-order signal snapshot")
        code_paths={
            "v10_forward":Path(__file__),
            "v10_walkforward":Path(v10.__file__),
            "signals":Path(v10.sig.__file__),
            "backtest_v82":Path(bt.__file__),
        }
        record=snapshot_data(prices,sectors,captured,args.master,code_paths)
        saved=write_once(dest,record)
        print(json.dumps({
            "snapshot":str(dest),"signal_date":record["signal_date"],
            "training_months":record["mature_training_months"],
            "eligible":record["signal_eligible"],
            "selected":sum(r["ml_selected"] for r in record["rows"]),
            "snapshot_hash":saved["record_hash"],
            "state":"RECORDED, NOT YET MATURE",
        },indent=2))
    else:
        count=0
        for path in sorted((directory/"snapshots").glob("*.json")):
            snap=read_verified(path)
            target=directory/"outcomes"/path.name
            if target.exists():
                old=read_verified(target)
                if old["source_snapshot_hash"]!=snap["record_hash"]:
                    raise ValueError(f"Previously settled outcome mismatch: {target}")
                continue
            try:
                record=settle_record(snap,prices,captured)
            except ValueError as exc:
                if "21 complete trading sessions have not elapsed" in str(exc):
                    print(f"Not matured: {path.name}: {exc}")
                    continue
                raise
            write_once(target,record)
            count+=1
        print(json.dumps({"new_outcomes":count,"ledger":str(directory)},indent=2))


if __name__=="__main__":
    main()
