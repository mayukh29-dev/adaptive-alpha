"""Public read-only V10 research-status schema and safe monitor-report exporter.

Public JSON is explicitly published into the deployed app repository, not
automatically synchronized from the owner's Windows laptop. No local paths,
model coefficients, price histories, secrets or individual user data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA="adaptive-alpha-public-monitor-1"
STATES={"NO_COMPLETED_NEW_SESSION","NEW_SESSION_DUE","MONITOR_ERROR"}
MAX_BYTES=32_000


def validate_public(payload):
    if not isinstance(payload,dict) or set(payload)!={
        "schema","published_utc","observed_utc","monitor_status",
        "parent_spy_date","latest_completed_session","next_session",
        "symbols_verified","research_status","publication_note","source_sha256"
    }:
        raise ValueError("Unexpected public fields")
    if payload["schema"]!=SCHEMA or payload["monitor_status"] not in STATES:
        raise ValueError("Unsupported schema/status")
    for key in ("published_utc","observed_utc"):
        dt=datetime.fromisoformat(payload[key].replace("Z","+00:00"))
        if dt.tzinfo is None:
            raise ValueError("Timestamp missing UTC offset")
    for key in ("parent_spy_date","latest_completed_session","next_session"):
        value=payload[key]
        if value is not None:
            datetime.strptime(value,"%Y-%m-%d")
    if payload["symbols_verified"] not in (None,108):
        raise ValueError("Unexpected ticker coverage")
    if payload["research_status"]!="RESEARCH_ONLY_NOT_VALIDATED":
        raise ValueError("Public signals must remain research-only")
    if payload["publication_note"]!="Manually published snapshot; not an automatically updating live feed.":
        raise ValueError("Publication note missing")
    h=payload["source_sha256"]
    if not isinstance(h,str) or len(h)!=64 or any(c not in "0123456789abcdef" for c in h):
        raise ValueError("Source checksum invalid")
    return payload


def prepare_public(raw, source_bytes, now):
    if not isinstance(raw,dict) or raw.get("status") not in STATES:
        raise ValueError("Not a recognized monitor result")
    if raw.get("mode")!="READ_ONLY_NO_VENDOR_DOWNLOAD":
        raise ValueError("Expected read-only monitor output")
    status=raw["status"]
    cal=raw.get("calendar",{})
    if status!="MONITOR_ERROR":
        if not isinstance(cal,dict) or cal.get("status")!=status:
            raise ValueError("Calendar status disagrees with monitor")
        coverage=raw.get("symbols_verified")
        if coverage!=108:
            raise ValueError("Incomplete monitoring verification")
    else:
        cal={}
        coverage=None
    observed=raw.get("evaluated_utc")
    if not isinstance(observed,str):
        raise ValueError("Missing monitoring observation timestamp")
    result={
        "schema":SCHEMA,
        "published_utc":now.astimezone(timezone.utc).isoformat(),
        "observed_utc":observed,
        "monitor_status":status,
        "parent_spy_date":cal.get("parent_spy_date"),
        "latest_completed_session":cal.get("latest_completed_session"),
        "next_session":cal.get("next_session_after_parent"),
        "symbols_verified":coverage,
        "research_status":"RESEARCH_ONLY_NOT_VALIDATED",
        "publication_note":"Manually published snapshot; not an automatically updating live feed.",
        "source_sha256":hashlib.sha256(source_bytes).hexdigest(),
    }
    return validate_public(result)


def read_public(path):
    path=Path(path)
    if not path.is_file():
        return None
    if path.stat().st_size>MAX_BYTES:
        raise ValueError("Public status file too large")
    return validate_public(json.loads(path.read_text(encoding="utf-8")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--monitor-report",required=True)
    parser.add_argument("--output",default="public/monitor_status.json")
    args=parser.parse_args()
    path=Path(args.monitor_report)
    if path.stat().st_size>MAX_BYTES:
        raise ValueError("Monitor report exceeds safe limit")
    blob=path.read_bytes()
    payload=prepare_public(json.loads(blob),blob,datetime.now(timezone.utc))
    target=Path(args.output)
    # This process is deliberately local and never commits/deploys a file.
    # A generated candidate may be inspected and published separately.
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError("Refusing to overwrite existing public status; archive old version first")
    target.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"status":"PUBLIC_STATUS_EXPORT_CREATED",
                      "output":str(target),
                      "published":False,
                      "note":"Review the JSON and commit it to the deployed repository separately."},indent=2))


if __name__=="__main__":
    main()
