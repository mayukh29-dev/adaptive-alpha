"""V10 stock-to-sector attribution audit using original realized holdings.

Requires v10_attribution.py's stock_month_contributions.csv plus the local
master and V10 monthly returns. Sector labels are RETROSPECTIVE, not
point-in-time memberships. Contributions are additive arithmetic pp.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit_sector_attribution(contributions: pd.DataFrame,
                             monthly: pd.DataFrame, sectors: dict[str,str],
                             cost_bps: float = 10.0):
    required={"signal_date","ticker","gross_portfolio_contribution_pp"}
    if not required.issubset(contributions):
        raise ValueError("Contribution table missing columns")
    required_month={"signal_date","strategy_return","turnover"}
    if not required_month.issubset(monthly):
        raise ValueError("Monthly return log missing columns")
    if cost_bps<0:
        raise ValueError("Cost bps must be nonnegative")
    c=contributions.copy()
    m=monthly.copy()
    c["signal_date"]=pd.to_datetime(c.signal_date).dt.normalize()
    m["signal_date"]=pd.to_datetime(m.signal_date).dt.normalize()
    if m.signal_date.duplicated().any():
        raise ValueError("Duplicate signal dates in monthly portfolio records")
    if c.duplicated(["signal_date","ticker"]).any():
        raise ValueError("Duplicate stock contribution in a monthly portfolio")
    if set(c.signal_date)!=set(m.signal_date):
        raise ValueError("Contribution months do not match monthly portfolio records")
    count=c.groupby("signal_date").size()
    if (count!=22).any():
        raise ValueError("Expected exactly 22 stock contributions per month")
    if c.ticker.isna().any() or not set(c.ticker).issubset(sectors):
        raise ValueError("Unknown ticker without sector membership")
    c["sector"]=c.ticker.map(sectors)
    c["gross_portfolio_contribution_pp"]=pd.to_numeric(
        c.gross_portfolio_contribution_pp,errors="raise")
    if not np.isfinite(c.gross_portfolio_contribution_pp).all():
        raise ValueError("Invalid contribution values")
    sector_counts=c.groupby(["signal_date","sector"]).size()
    if (sector_counts!=2).any() or c.groupby("signal_date").sector.nunique().ne(11).any():
        raise ValueError("Expected exactly 2 holdings from each of 11 sectors each month")
    grouped=c.groupby(["signal_date","sector"],as_index=False).agg(
        contribution_pp=("gross_portfolio_contribution_pp","sum"),
        holdings=("ticker","size")
    )
    gross=grouped.groupby("signal_date").contribution_pp.sum().sort_index()
    recorded=m.set_index("signal_date").sort_index()
    net=(gross-cost_bps*recorded.turnover.astype(float)/100.0)
    target=recorded.strategy_return.astype(float)*100.0
    discrepancy=(net-target).abs()
    if not np.isfinite(discrepancy).all() or discrepancy.max()>1e-6:
        raise ValueError("Sector returns do not reconcile to monthly net portfolio return")
    summary=grouped.groupby("sector",as_index=False).agg(
        additive_gross_contribution_pp=("contribution_pp","sum"),
        months=("signal_date","nunique")
    ).sort_values("additive_gross_contribution_pp",ascending=False)
    years=grouped.assign(year=grouped.signal_date.dt.year).groupby(
        ["year","sector"],as_index=False).contribution_pp.sum()
    return grouped, summary, years, {
        "months":len(recorded),"holdings_per_month":22,"sectors":11,
        "max_abs_reconciliation_error_pp":float(discrepancy.max()),
        "gross_additive_contribution_pp":float(gross.sum()),
        "turnover_costs_additive_pp":float((cost_bps*recorded.turnover/100).sum()),
        "notes":[
            "Sector classifications are retrospective; do not imply historical membership",
            "Additive percentage-point contributions are not sector CAGR or sector index returns",
            "Gross contributions allocated by holding sector; portfolio turnover costs are shown separately",
            "No counterfactual sector-neutral portfolio has been simulated",
            "This analysis does not establish predictive validity or adjust anomalous prices",
        ]
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--contributions",
                   default="v10_rolling_60/recovery_attribution/stock_month_contributions.csv")
    p.add_argument("--monthly",default="v10_rolling_60/recovery_monthly.csv")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--output",default="v10_sector_attribution")
    p.add_argument("--cost-bps",type=float,default=10.0)
    p.add_argument("--split",choices=("validation","test","all"),default="test")
    args=p.parse_args()
    import backtest_v82 as bt
    sector_map={r["ticker"]:r["sector"] for r in bt.read_master(args.master)}
    contributions=pd.read_csv(args.contributions)
    monthly=pd.read_csv(args.monthly)
    if args.split!="all":
        if "split" not in monthly:
            raise ValueError("Monthly file is missing split column")
        monthly=monthly.loc[monthly.split==args.split]
    if monthly.empty:
        raise ValueError("No monthly rows in selected split")
    selected_dates=set(monthly.signal_date.astype(str))
    contributions=contributions.loc[contributions.signal_date.astype(str).isin(selected_dates)]
    a,b,c,metadata=audit_sector_attribution(contributions,monthly,sector_map,args.cost_bps)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    a.to_csv(out/"sector_month_contributions.csv",index=False)
    b.to_csv(out/"sector_total_contributions.csv",index=False)
    c.to_csv(out/"sector_year_contributions.csv",index=False)
    (out/"sector_attribution_summary.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
