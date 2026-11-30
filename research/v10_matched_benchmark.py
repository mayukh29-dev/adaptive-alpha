"""Sector-matched V10 Recovery benchmarks, built from signal-date eligibility.

Random controls: two independently selected eligible names per sector at each
rebalance; fixed seed, identical V10 monthly dates and the same turnover-cost
formula. Equal-sector eligible basket: all eligible names, sector weights 1/11.
The original model monthly log is NEVER regenerated. Missing future prices
for signal-date eligible stocks fail closed rather than introduce survivorship.

Historical retrospective universe/sector labels; 2023+ is already consulted.
This is not independent evidence of predictive skill or live returns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "momentum", "recovery", "return_21", "return_63", "return_126",
    "rs_63", "trend_50_200", "vol_63", "drawdown_126",
    "rebound_126", "distance_high_126", "momentum_sector_pct",
    "recovery_sector_pct",
)


def eligible_on_date(when, end, prices, features, sectors):
    """Match V10's eligibility on signal date; no future-data filtering."""
    current = prices.loc[when]
    later = prices.loc[end]
    groups = {sector: [] for sector in sorted(set(sectors.values()))}
    for ticker, sector in sectors.items():
        p0 = float(current[ticker])
        if not np.isfinite(p0) or p0 <= 0:
            continue
        vals=[float(features[f].at[when,ticker]) for f in FEATURE_NAMES]
        if not np.isfinite(vals).all():
            continue
        p1=float(later[ticker])
        if not np.isfinite(p1) or p1 <= 0:
            raise ValueError(
                f"{ticker} {when.date()}: eligible at signal, unavailable at end. "
                "Audit delisting or corporate actions rather than dropping it.")
        groups[sector].append((ticker,p1/p0-1))
    short={sector:len(v) for sector,v in groups.items() if len(v)<2}
    if short:
        raise ValueError(f"{when.date()}: insufficient eligible holdings: {short}")
    return groups


def weights_for(groups, mode, rng=None):
    weights={}
    for sector, stocks in groups.items():
        if mode=="random":
            if rng is None:raise ValueError("Random control requires RNG")
            positions=rng.choice(len(stocks),size=2,replace=False)
            chosen=[stocks[int(i)][0] for i in positions]
            allocation=1/22
        elif mode=="eligible_basket":
            chosen=[t for t,_ in stocks]
            allocation=1/(11*len(chosen))
        else:
            raise ValueError("Unknown control")
        for ticker in chosen:
            weights[ticker]=allocation
    if not np.isclose(sum(weights.values()),1,atol=1e-12):
        raise ValueError("Control weights do not sum to one")
    return weights


def portfolio_path(groups_by_month, mode, cost_bps=10.0, seed=2026):
    if cost_bps<0 or not np.isfinite(cost_bps):
        raise ValueError("Invalid transaction cost")
    rng=np.random.default_rng(seed)
    previous={}
    rows=[]
    for when,end,groups in groups_by_month:
        weights=weights_for(groups,mode,rng)
        returns={t:r for stocks in groups.values() for t,r in stocks}
        turnover=sum(abs(weights.get(t,0)-previous.get(t,0))
                     for t in weights.keys() | previous.keys())
        gross=sum(weight*returns[t] for t,weight in weights.items())
        net=gross-turnover*cost_bps/10000
        if not np.isfinite(net) or net<=-1:
            raise ValueError(f"Invalid control return at {when}")
        rows.append({
            "signal_date":str(when.date()),"next_date":str(end.date()),
            "strategy_return":float(net),"gross_return":float(gross),
            "turnover":float(turnover),"holdings":len(weights)
        })
        previous=weights
    return pd.DataFrame(rows)


def stats(frame):
    series=np.asarray(frame.strategy_return,dtype=float)
    if not len(series) or not np.isfinite(series).all() or np.any(series<=-1):
        raise ValueError("Invalid monthly returns")
    years=(pd.Timestamp(frame.iloc[-1].next_date)-
           pd.Timestamp(frame.iloc[0].signal_date)).days/365.25
    if years<=0:raise ValueError("Invalid date span")
    curve=np.r_[1.,np.cumprod(1+series)]
    dd=curve/np.maximum.accumulate(curve)-1
    return {
        "months":len(frame),
        "cagr_pct":float((curve[-1]**(1/years)-1)*100),
        "total_return_pct":float((curve[-1]-1)*100),
        "max_drawdown_pct":float(dd.min()*100),
        "turnover_sum":float(frame.turnover.sum()) if "turnover" in frame else None,
    }


def aligned_months(model, prices, features, sectors):
    if model.empty or model.signal_date.duplicated().any():
        raise ValueError("Missing or duplicate model monthly dates")
    if len(set(sectors.values()))!=11:
        raise ValueError("Expected 11 sectors")
    if len(prices.index)!=len(prices.index.unique()):
        raise ValueError("Duplicate price dates")
    months=[]
    for _,row in model.iterrows():
        when=pd.Timestamp(row.signal_date)
        end=pd.Timestamp(row.next_date)
        if when not in prices.index or end not in prices.index or end<=when:
            raise ValueError("Signal/end date not found in historical price panel")
        if not np.isfinite(prices.at[when,"SPY"]) or not np.isfinite(prices.at[end,"SPY"]):
            raise ValueError("Benchmark price unavailable")
        groups=eligible_on_date(when,end,prices,features,sectors)
        if "n_eligible" in model.columns and int(row.n_eligible)!=sum(map(len,groups.values())):
            raise ValueError(f"{when.date()}: model/control eligibility differs")
        months.append((when,end,groups))
    return months


def recost_monthly(frame, source_cost_bps, target_cost_bps):
    """Reprice stored net returns; no model refit, reselection, or slippage modeling."""
    if not (np.isfinite(source_cost_bps) and np.isfinite(target_cost_bps)
            and source_cost_bps >= 0 and target_cost_bps >= 0):
        raise ValueError("Costs must be finite and nonnegative")
    if not {"strategy_return", "turnover"}.issubset(frame.columns):
        raise ValueError("Stored strategy requires net return and turnover")
    result=frame.copy()
    returns=pd.to_numeric(result.strategy_return,errors="raise").to_numpy(dtype=float)
    turns=pd.to_numeric(result.turnover,errors="raise").to_numpy(dtype=float)
    if not np.isfinite(returns).all() or not np.isfinite(turns).all() or (turns<0).any():
        raise ValueError("Invalid stored returns or turnover")
    adjusted=returns-turns*(target_cost_bps-source_cost_bps)/10000
    if np.any(adjusted<=-1):
        raise ValueError("Adjusted monthly return at or below -100%")
    result["strategy_return"]=adjusted
    return result


def compare(model, simple, baskets, random_paths):
    if list(model.signal_date)!=list(simple.signal_date):
        raise ValueError("Model and rule baseline dates are not aligned")
    if list(model.next_date)!=list(simple.next_date):
        raise ValueError("Model and rule baseline ends are not aligned")
    summary={
        "recovery_ml":stats(model),
        "simple_recovery_rule":stats(simple),
        "all_eligible_equal_sector":stats(baskets),
        "spy":stats(model[["signal_date","next_date","spy_return"]].rename(
            columns={"spy_return":"strategy_return"})),
    }
    simulations=np.array([stats(path)["cagr_pct"] for path in random_paths])
    observed=summary["recovery_ml"]["cagr_pct"]
    summary["random_control"]={
        "simulations":len(random_paths),
        "median_cagr_pct":float(np.median(simulations)),
        "p05_cagr_pct":float(np.quantile(simulations,.05)),
        "p95_cagr_pct":float(np.quantile(simulations,.95)),
        "fraction_random_below_recovery":float(np.mean(simulations<observed)),
        "fraction_random_at_or_above_recovery":float(np.mean(simulations>=observed)),
    }
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--history",default="history")
    p.add_argument("--source",default="v10_rolling_60")
    p.add_argument("--output",default="v10_matched_benchmarks")
    p.add_argument("--split",choices=("test","validation"),default="test")
    p.add_argument("--simulations",type=int,default=500)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--cost-bps",type=float,default=10.)
    p.add_argument("--source-cost-bps",type=float,default=10.,
                   help="Original cost embedded in stored V10 monthly returns")
    p.add_argument("--exclude-tickers",nargs="*",default=["NWE","CHRD","NCMI"])
    args=p.parse_args()
    if args.simulations<1 or args.cost_bps<0 or args.source_cost_bps<0:
        p.error("simulations must be positive and cost-bps nonnegative")
    import backtest_v82 as bt
    import v10_walkforward as v10
    sectors={r["ticker"]:r["sector"] for r in bt.read_master(args.master)
             if r["ticker"] not in args.exclude_tickers}
    source=Path(args.source)
    evaluation_file=source/"evaluation.json"
    if not evaluation_file.exists():
        raise ValueError("Source evaluation.json required to verify stored return costs")
    evaluation=json.loads(evaluation_file.read_text(encoding="utf-8"))
    recorded_cost=evaluation.get("cost_bps")
    if type(recorded_cost) not in (int,float) or not np.isfinite(recorded_cost):
        raise ValueError("Source evaluation.json lacks valid cost_bps")
    if not np.isclose(float(recorded_cost),args.source_cost_bps,atol=1e-10):
        raise ValueError(f"Stored results used {recorded_cost} bps, not {args.source_cost_bps} bps")
    model=pd.read_csv(source/"recovery_monthly.csv")
    simple=pd.read_csv(source/"recovery_baseline_monthly.csv")
    model=model.loc[model.split==args.split].reset_index(drop=True)
    simple=simple.loc[simple.split==args.split].reset_index(drop=True)
    model=recost_monthly(model,args.source_cost_bps,args.cost_bps)
    simple=recost_monthly(simple,args.source_cost_bps,args.cost_bps)
    if model.empty or simple.empty:
        raise ValueError("Selected split has no monthly observations")
    if len(model)!=len(simple) or list(model.signal_date)!=list(simple.signal_date):
        raise ValueError("Monthly model and baseline samples mismatch")
    if model[["signal_date","next_date"]].isna().any().any():
        raise ValueError("Missing model period dates")
    prices=bt.load_prices(args.history,["SPY"]+list(sectors))
    features=v10.features_for_panel(prices,sectors)
    months=aligned_months(model,prices,features,sectors)
    basket=portfolio_path(months,"eligible_basket",args.cost_bps)
    random_paths=[portfolio_path(months,"random",args.cost_bps,args.seed+i)
                  for i in range(args.simulations)]
    # Exact same dates; SPY and historical ML are taken from the original log.
    report=compare(model,simple,basket,random_paths)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    basket.to_csv(output/"eligible_sector_basket_monthly.csv",index=False)
    pd.DataFrame([{
        "simulation":i,"seed":args.seed+i,**stats(path)
    } for i,path in enumerate(random_paths)]).to_csv(
        output/"random_sector_portfolios.csv",index=False)
    doc={
        "status":"UNVALIDATED / RETROSPECTIVELY SELECTED UNIVERSE",
        "period":args.split,"source":str(source),"simulations":args.simulations,
        "seed":args.seed,"cost_bps":args.cost_bps,
        "source_cost_bps":args.source_cost_bps,
        "reprice_method":"algebraic turnover-fee adjustment without refitting or reselection",
        "excluded":sorted(args.exclude_tickers),
        "matched_results":report,
        "warnings":[
            "Matched sector constraints use retrospective sector assignments",
            "Eligible stocks require V10 signal-date feature completeness; a missing future close causes a hard failure, never silent future filtering",
            "All strategy and control returns use the requested modeled bps fee; stored model/rule returns adjusted algebraically using turnover",
            "Cost sensitivity does not rerun selection or model fitting; spreads, slippage, impact and taxes excluded",
            "Random controls match selection count, sector weights, dates and cost FORMULA but not identical turnover or execution",
            "Equal-sector eligible basket matches sector weight but holds a different number of stocks",
            "Historical adjusted prices and outliers remain subject to audit",
            "2023+ test has already informed model selection; no untouched evaluation",
            "Empirical random percentile is not a formal p-value or proof of predictive skill",
            "Only monthly-close price proxies and approximate transaction costs; not investable live returns",
        ]
    }
    (output/"benchmark_summary.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    print(json.dumps(doc,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
