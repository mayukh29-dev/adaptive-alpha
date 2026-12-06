"""NYSE core-session calendar and conservative end-of-day availability gate.

pandas_market_calendars includes scheduled full holidays and early closes.
This is a calendar approximation, NOT a live exchange status feed. Unexpected
closures and vendor delays must still block forward recording.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone, time
from zoneinfo import ZoneInfo

import pandas as pd

ET=ZoneInfo("America/New_York")
SETTLE_ET=time(18,0)


def _schedule(start, end):
    try:
        import pandas_market_calendars as mcal
    except ImportError as exc:
        raise RuntimeError("Install exchange calendar: python -m pip install pandas_market_calendars") from exc
    cal=mcal.get_calendar("NYSE")
    result=cal.schedule(start_date=str(pd.Timestamp(start).date()),
                        end_date=str(pd.Timestamp(end).date()))
    if result.empty:
        raise ValueError("NYSE calendar returned no trading sessions")
    return result


def ready_at_utc(day, market_close):
    """Require exchange close and no earlier than 18:00 US Eastern."""
    date=pd.Timestamp(day).date()
    conservative=datetime.combine(date,SETTLE_ET,tzinfo=ET)
    official=pd.Timestamp(market_close).to_pydatetime()
    if official.tzinfo is None:
        raise ValueError("Exchange closing timestamp lacks timezone")
    return max(conservative,official+timedelta(hours=2)).astimezone(timezone.utc)


def calendar_state(now=None):
    """Expected last fully settled regular session and next eligible session."""
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Expected timezone-aware current time")
    local=now.astimezone(ET)
    schedule=_schedule(local.date()-timedelta(days=45),
                       local.date()+timedelta(days=45))
    completed=[]
    upcoming=[]
    for date,row in schedule.iterrows():
        at=ready_at_utc(date,row["market_close"])
        d=str(pd.Timestamp(date).date())
        event={"session":d,"close_utc":pd.Timestamp(row["market_close"]).isoformat(),
               "data_ready_after_utc":at.isoformat(),
               "early_close":bool(pd.Timestamp(row["market_close"]).tz_convert(ET).hour<16)}
        if at<=now:
            completed.append(event)
        else:
            upcoming.append(event)
    if not completed or not upcoming:
        raise ValueError("Insufficient calendar horizon")
    return {"calendar":"NYSE_CORE","last_completed":completed[-1],
            "next_available":upcoming[0],
            "asof_utc":now.isoformat(),
            "disclaimer":"Calendar is not proof vendor data are final or exchange was open despite unscheduled closure."}


def validate_spy_session(spy_date, now=None):
    """Require the vendor SPY date exactly matches latest completed NYSE session."""
    result=calendar_state(now)
    expected=result["last_completed"]["session"]
    got=str(pd.Timestamp(spy_date).date())
    if got!=expected:
        raise ValueError(f"SPY vendor date {got} != last settled NYSE session {expected}; "
                         "reject stale, future, or premature market data")
    return result


def last_month_session(day):
    """True last planned NYSE trading date of this calendar month."""
    d=pd.Timestamp(day).date()
    start=d.replace(day=1)
    end=(pd.Timestamp(start)+pd.offsets.MonthEnd(0)).date()
    schedule=_schedule(start,end)
    return pd.Timestamp(schedule.index[-1]).normalize()


def is_month_end_session(day):
    day=pd.Timestamp(day).normalize()
    return day==last_month_session(day)
