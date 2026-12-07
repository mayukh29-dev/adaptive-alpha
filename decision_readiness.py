"""Decision-readiness governance for Adaptive Alpha.

This is a FAIL-CLOSED audit layer, not a recommender or brokerage integration.
A positive trading label is NEVER emitted here. Any future action engine must
have independent security-data audits, prospective evaluation, risk controls,
and an explicitly approved policy before labels can be promoted.

Research results alone, even excellent historical CAGR, do not grant approval.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

REQUIRED_FORWARD_MONTHS=24
VALIDATION_POLICY_VERSION="adaptive-alpha-decision-readiness-1"


def evidence_gates(public_status: dict | None,
                   forward_report: dict | None = None,
                   *,
                   now: datetime | None = None,
                   price_audit_approved: bool = False,
                   point_in_time_universe_certified: bool = False,
                   independent_holdout_reviewed: bool = False,
                   execution_cost_audit_approved: bool = False,
                   risk_and_suitability_approved: bool = False) -> dict[str, Any]:
    """Assess readiness and return reasons; never authorize live decisions.

    Review booleans are attestations for a checklist display ONLY. They never
    enable the system by themselves, and no API option can authorize trades.
    """
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Current time must have timezone")
    gates=[]
    def gate(identifier,passed,why):
        gates.append({"id":identifier,"passed":bool(passed),"details":why})

    if not public_status:
        gate("public_market_data",False,"No published market monitoring record")
    else:
        observed=public_status.get("observed_utc")
        try:
            asof=datetime.fromisoformat(str(observed).replace("Z","+00:00"))
            if asof.tzinfo is None: raise ValueError("missing timezone")
            age=(now-asof).total_seconds()/86400
            recent=0<=age<=2
        except (ValueError,TypeError,OverflowError):
            recent=False
        acceptable=(public_status.get("schema")=="adaptive-alpha-public-monitor-1"
                    and public_status.get("symbols_verified")==108
                    and public_status.get("monitor_status")=="NO_COMPLETED_NEW_SESSION"
                    and recent)
        gate("public_market_data",acceptable,
             "Requires a fresh (<48h) published 108-symbol monitor with no refresh due")
    gate("price_integrity",price_audit_approved,
         "Independent dividend/split, delisting and price-outlier reconciliation")
    gate("point_in_time_universe",point_in_time_universe_certified,
         "Historical constituents and sector membership verified as-of each date")
    gate("independent_holdout",independent_holdout_reviewed,
         "Unconsulted evaluation period and multiple-testing controls reviewed")

    observations=[]
    if isinstance(forward_report,dict) and forward_report.get("status")=="FORWARD_OBSERVATION_ONLY":
        rows=forward_report.get("observations")
        if isinstance(rows,list) and forward_report.get("matured_signal_dates")==len(rows):
            observations=rows
    dates=[]
    for x in observations:
        if not isinstance(x,dict): continue
        date=x.get("signal_date")
        try:
            dt=datetime.strptime(date,"%Y-%m-%d").date()
        except (ValueError,TypeError): continue
        if dt<=now.date():
            dates.append(str(dt))
    distinct_months={date[:7] for date in dates}
    complete=(len(distinct_months)>=REQUIRED_FORWARD_MONTHS
              and len(distinct_months)==len(dates)
              and len(dates)==len(observations))
    gate("prospective_observations",complete,
         f"Requires at least {REQUIRED_FORWARD_MONTHS} distinct, matured, immutable "
         f"prospective monthly observations; currently {len(distinct_months)}")
    # Counts are only an evidence floor. Correlation/MAE alone are not
    # profitability, probability calibration or economic-value certification.
    gate("execution_economics",execution_cost_audit_approved,
         "Out-of-sample returns compared with SPY and matched baselines after fees, "
         "spread, slippage, liquidity and realistic fill timing")
    gate("portfolio_risk_and_suitability",risk_and_suitability_approved,
         "Position limits, concentration, drawdown, exposure, user portfolio state "
         "and permitted scope reviewed; SELL requires holdings context")

    # This policy never automatically authorizes actions even if every gate
    # becomes true. An explicitly separate, audited approval release is needed.
    return {
        "policy_version":VALIDATION_POLICY_VERSION,
        "status":"RESEARCH_ONLY_NOT_AUTHORIZED",
        "can_publish_buy_hold_sell":False,
        "can_execute_trades":False,
        "gates_passed":sum(x["passed"] for x in gates),
        "gates_total":len(gates),
        "gates":gates,
        "note":"This is a governance checklist. No historical or paper evidence "
               "automatically licenses actionable investment advice or trading.",
    }
