"""NYSE calendar gate for V10 refresh and month-end snapshot operations.

Schedule is provided by pandas_market_calendars. Fail closed if missing.
Uses 2h settlement buffer after each scheduled closing bell, including early
closes, instead of weekday approximation. This is calendar code, not an
authoritative live exchange status feed or confirmation of vendor settlement.
"""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
import pandas as pd

NEW_YORK=ZoneInfo("America/New_York")
SETTLEMENT_BUFFER=timedelta(hours=2)

def nyse_schedule(start,end):
    try:
        import pandas_market_calendars as mcal
    except ImportError as exc:
        raise RuntimeError("Required NYSE calendar unavailable; install pandas_market_calendars") from exc
    sched=mcal.get_calendar("NYSE").schedule(start_date=str(pd.Timestamp(start).date()),
                                             end_date=str(pd.Timestamp(end).date()))
    if not {"market_open","market_close"}.issubset(sched.columns):
        raise RuntimeError("NYSE schedule missing market_open/market_close")
    return sched

def completed_sessions(now,lookback_days=45):
    if now.tzinfo is None:
        raise ValueError("Time must be timezone-aware")
    now_utc=now.astimezone(timezone.utc)
    end=now_utc.astimezone(NEW_YORK).date()
    begin=end-timedelta(days=lookback_days)
    sched=nyse_schedule(begin,end)
    return sched.loc[sched["market_close"]+pd.Timedelta(hours=2)<=pd.Timestamp(now_utc)]

def readiness(now, parent_spy_date):
    """Status for deciding whether a new *completed* NYSE session exists."""
    completed=completed_sessions(now)
    if completed.empty:
        raise RuntimeError("No completed NYSE sessions in calendar lookback")
    parent=pd.Timestamp(parent_spy_date).normalize()
    latest=pd.Timestamp(completed.index[-1]).normalize()
    next_sess=nyse_schedule(parent.date()+timedelta(days=1),
                            now.astimezone(NEW_YORK).date()+timedelta(days=10))
    future=next_sess.index[next_sess.index>parent]
    next_day=str(pd.Timestamp(future[0]).date()) if len(future) else None
    return {
        "status":"NEW_SESSION_DUE" if latest>parent else "NO_COMPLETED_NEW_SESSION",
        "parent_spy_date":str(parent.date()),
        "latest_completed_session":str(latest.date()),
        "next_session_after_parent":next_day,
        "checked_utc":now.astimezone(timezone.utc).isoformat(),
        "note":"Scheduled exchange sessions plus 2h buffer; no vendor availability guarantee.",
    }

def assert_complete_signal_session(last,now,require_month_end=True):
    """Require that the exact session has completed and is actual NYSE month-end."""
    day=pd.Timestamp(last).normalize()
    schedule=nyse_schedule(day.date(),day.date())
    if schedule.empty or day not in schedule.index:
        raise ValueError(f"{day.date()} is not a scheduled NYSE session")
    close=schedule.at[day,"market_close"].to_pydatetime()
    now_utc=now.astimezone(timezone.utc)
    if now_utc<close+SETTLEMENT_BUFFER:
        raise ValueError(f"{day.date()} closing prices are not past 2h settlement window")
    if require_month_end:
        month_start=day.replace(day=1)
        month_end=day+pd.offsets.MonthEnd(0)
        month_schedule=nyse_schedule(month_start.date(),month_end.date())
        if month_schedule.empty or day!=pd.Timestamp(month_schedule.index[-1]):
            expected=str(pd.Timestamp(month_schedule.index[-1]).date()) if len(month_schedule) else "unknown"
            raise ValueError(f"{day.date()} is not NYSE month-end (expected {expected})")
    return day

def main():
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument("--parent-spy-date",required=True)
    a=p.parse_args()
    print(json.dumps(readiness(datetime.now(timezone.utc),a.parent_spy_date),indent=2))

if __name__=="__main__":
    main()
