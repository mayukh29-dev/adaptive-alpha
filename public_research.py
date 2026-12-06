"""Public Adaptive Alpha research publication contract.

Only deliberately curated, versioned JSON within this repository is rendered.
No network calls, local filesystem fallbacks, private user uploads, or implied
live trading recommendations. Unverified or missing publications fail closed.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA="adaptive-alpha-public-research-v1"
ALLOWED_STATES={"NO_COMPLETED_NEW_SESSION","NEW_SESSION_DUE","MONITOR_ERROR"}
ALLOWED_RESEARCH={"NO_FORWARD_OBSERVATION","FROZEN_FORWARD_OBSERVATION"}
MAX_BYTES=200_000


def _utc_datetime(value):
    if not isinstance(value,str):
        raise ValueError("Missing UTC timestamp")
    parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def load_publication(path):
    source=Path(path)
    if not source.is_file():
        return None
    if source.stat().st_size>MAX_BYTES:
        raise ValueError("Public research file too large")
    data=json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data,dict) or data.get("schema")!=SCHEMA:
        raise ValueError("Unexpected public publication schema")
    if data.get("monitor_status") not in ALLOWED_STATES:
        raise ValueError("Unexpected public monitor status")
    if data.get("research_status") not in ALLOWED_RESEARCH:
        raise ValueError("Unexpected public research status")
    if data.get("data_quality")!="PROVISIONAL_CORPORATE_ACTIONS_UNVERIFIED":
        raise ValueError("Unrecognized dataset quality state")
    _utc_datetime(data.get("published_utc"))
    if data.get("last_data_session") is not None:
        from datetime import date
        date.fromisoformat(data["last_data_session"])
    if data.get("monitor_checked_utc") is not None:
        _utc_datetime(data["monitor_checked_utc"])
    if data.get("research_status")=="FROZEN_FORWARD_OBSERVATION":
        date_text=data.get("research_signal_date")
        if not date_text:
            raise ValueError("Missing forward signal date")
        from datetime import date
        date.fromisoformat(date_text)
        rows=data.get("observed_holdings")
        if not isinstance(rows,list) or len(rows)!=22:
            raise ValueError("Forward selection must have exactly 22 names")
        if len(set(rows))!=22 or any(not isinstance(x,str) or
                                      not x.isupper() or len(x)>12 for x in rows):
            raise ValueError("Invalid forward observed tickers")
        h=data.get("snapshot_record_hash")
        if not isinstance(h,str) or len(h)!=64 or any(x not in "0123456789abcdef" for x in h):
            raise ValueError("Missing snapshot hash")
    else:
        if data.get("observed_holdings"):
            raise ValueError("Unrecorded observations cannot contain holdings")
    return data


def publication_age_hours(data, now=None):
    now=now or datetime.now(timezone.utc)
    age=(now-_utc_datetime(data["published_utc"])).total_seconds()/3600
    return max(0.,age)
