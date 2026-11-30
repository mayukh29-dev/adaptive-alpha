"""Strict reader for V10 model-review summaries.

These are historical, retrospectively selected experiments. The reader never
infers live-trading eligibility and never grants deployment permission.
"""
from __future__ import annotations

import json
import math

import pandas as pd

REQUIRED_SPLITS = ("validation_2021_2022", "previously_consulted_2023_onward")
WINDOWS = ("expanding", "rolling_36", "rolling_60")
STRATEGIES = ("momentum", "recovery", "hybrid")
NUMERIC_FIELDS = ("portfolio_cagr_pct", "spy_cagr_pct", "max_drawdown_pct", "mean_rank_ic")


def load_review_json(source) -> dict:
    """Accept file-like bytes or path, validate schema and disallow invented values."""
    if hasattr(source, "read"):
        raw = source.read()
    else:
        from pathlib import Path
        raw = Path(source).read_bytes()
    if len(raw) > 2_000_000:
        raise ValueError("Research report exceeds 2 MB")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid research report JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("Report must be a JSON object")
    for key in REQUIRED_SPLITS:
        items = data.get(key)
        if not isinstance(items, list):
            raise ValueError(f"Missing experiment split: {key}")
        seen = set()
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Experiment rows must be objects")
            window, strategy = item.get("window"), item.get("strategy")
            if window not in WINDOWS or strategy not in STRATEGIES:
                raise ValueError("Unknown model window or strategy")
            if (window, strategy) in seen:
                raise ValueError("Duplicate model/window row")
            seen.add((window, strategy))
            months = item.get("months")
            if type(months) is not int or months < 0:
                raise ValueError("Invalid month count")
            for field in NUMERIC_FIELDS:
                val = item.get(field)
                if val is not None and (
                    isinstance(val, bool) or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(f"Invalid value in {field}")
            if months and item.get("portfolio_cagr_pct") is None:
                raise ValueError("Nonempty experiment lacks portfolio CAGR")
        if len(seen) != len(WINDOWS)*len(STRATEGIES):
            raise ValueError("Expected every strategy/window combination in each split")
    return data


def split_table(report: dict, split: str) -> pd.DataFrame:
    if split not in REQUIRED_SPLITS:
        raise ValueError("Unknown split")
    fields = ("window", "strategy", "months", "portfolio_cagr_pct",
              "spy_cagr_pct", "max_drawdown_pct", "mean_rank_ic")
    return pd.DataFrame(
        [{field: row.get(field) for field in fields} for row in report[split]]
    )


def research_readiness(report: dict | None) -> list[dict]:
    """Evidence checklist. Parsing success is NOT model validation."""
    findings = [
        ("Time-separated V10 experiment report", report is not None,
         "Requires an uploaded V10 review_summary.json created locally."),
        ("Historical adjusted-price audit complete", False,
         "Independent corporate-action checks and return-outlier dispositions are missing."),
        ("Point-in-time universe and financial inputs", False,
         "Retrospective stock/sector selection and missing historical fundamentals remain."),
        ("Independent untouched evaluation", False,
         "Previously inspected 2023+ results cannot be treated as untouched holdout."),
        ("Live V10 inference parity and monitoring", False,
         "Dashboard prediction.py is not the V10 walk-forward research model."),
    ]
    if report is not None and report.get("needs_recovery_attribution", True):
        findings.append(("Recovery rolling-60 stock attribution", False,
                         "Run stock attribution and regenerate the model-review report."))
    elif report is not None:
        findings.append(("Recovery rolling-60 attribution attached", True,
                         "Review concentration and return-outlier effects before any validation claim."))
    return [{"Check":label,"Status":"Recorded" if ok else "Outstanding","Details":details}
            for label,ok,details in findings]
