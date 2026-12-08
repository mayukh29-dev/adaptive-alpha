"""AA-PREDICT-002: prospective-safe historical *development* comparison.

Eight arms use shared as-of monthly features and 21-session future excess
returns. v1 arms are RE-TRAINED v1 feature benchmarks, not original published
artifacts or the frozen V10. v2 arms introduce multi-horizon relative momentum,
reversal/stabilization and joint factors. The same v2 Hybrid features are fit
with regression, binary classification, and cross-sectional ranking objectives.

No hyperparameter search, no fresh holdout, no approval to trade. Local
historical 107-stock universe is retrospective, and adjusted vendor prices
require manual auditing. All 2021+ samples have already been consulted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import signals

VERSION = "AA-PREDICT-002"
H = 21
TRAIN_MONTHS = 60
MIN_MONTHS = 24
ALPHA = 50.0
COST_BPS = 25.0
SPLITS = {"validation":("2021-01-01","2022-12-31"),
          "test":("2023-01-01",None)}
MOMENTUM_V2 = ("return_21","return_63","return_126","relative_21","relative_63",
               "relative_126","acceleration","trend_50_200","vol_change")
RECOVERY_V2 = ("recovery","drawdown_126","rebound_126","drawdown_change_21",
               "relative_21","relative_63","acceleration","vol_change",
               "return_21")
HYBRID_V2 = tuple(dict.fromkeys(MOMENTUM_V2 + RECOVERY_V2))
ARMS = {
    "v1_momentum_ridge": ("ridge", ("momentum",)),
    "v1_recovery_ridge": ("ridge", ("recovery",)),
    "v1_hybrid_ridge": ("ridge", ("momentum","recovery","interaction")),
    "v2_momentum_ridge": ("ridge", MOMENTUM_V2),
    "v2_recovery_ridge": ("ridge", RECOVERY_V2),
    "v2_hybrid_ridge": ("ridge", HYBRID_V2),
    "v2_hybrid_direction": ("logistic", HYBRID_V2),
    "v2_hybrid_rank": ("rank", HYBRID_V2),
}
LABELS = ("BUY CANDIDATE","HOLD / WATCH","AVOID CANDIDATE")


def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def build_features(prices):
    """Vectorized indicator panel with no future-looking windows."""
    p=prices.drop(columns="SPY").astype(float).where(lambda x:x>0)
    spy=prices["SPY"].astype(float).where(lambda x:x>0)
    rets=p.pct_change(fill_method=None)
    mom,rec,_=signals.indicators(p)
    look=lambda n:p.div(p.shift(n)).sub(1)
    spy_look=lambda n:spy.div(spy.shift(n)).sub(1)
    r21,r63,r126=look(21),look(63),look(126)
    lo=p.rolling(126,min_periods=126).min()
    hi=p.rolling(126,min_periods=126).max()
    dd=p.div(hi).sub(1)
    vol21=rets.rolling(21,min_periods=21).std()*np.sqrt(252)
    vol63=rets.rolling(63,min_periods=63).std()*np.sqrt(252)
    frames={
        "momentum":mom,
        "recovery":rec,
        "interaction":mom*rec/100,
        "return_21":r21,
        "return_63":r63,
        "return_126":r126,
        "relative_21":r21.sub(spy_look(21),axis=0),
        "relative_63":r63.sub(spy_look(63),axis=0),
        "relative_126":r126.sub(spy_look(126),axis=0),
        "acceleration":r21-r63/3,
        "trend_50_200":p.rolling(50,min_periods=50).mean().div(
            p.rolling(200,min_periods=200).mean()).sub(1),
        "vol_change":vol21-vol63,
        "drawdown_126":dd,
        "rebound_126":p.div(lo).sub(1),
        "drawdown_change_21":dd-dd.shift(21),
    }
    # Complete 201-session as-of daily history, including lagged drawdown.
    valid=p.notna().rolling(201,min_periods=201).sum().eq(201)
    return {name:df.where(valid) for name,df in frames.items()}


def month_ends(index):
    return list(pd.Series(index,index=index).groupby(index.to_period("M")).last())


def make_rows(prices, feature_panels):
    if not isinstance(prices.index,pd.DatetimeIndex) or prices.index.has_duplicates or not prices.index.is_monotonic_increasing or prices.index.tz is not None:
        raise ValueError("Require sorted, unique, exchange-local daily dates")
    if "SPY" not in prices or len(prices.columns)<2 or prices.columns.duplicated().any():
        raise ValueError("Need SPY and at least one unique stock")
    needed=set(f for _,cols in ARMS.values() for f in cols)
    if not needed.issubset(feature_panels):
        raise ValueError("Missing required as-of feature panel")
    stocks=sorted(c for c in prices if c!="SPY")
    rows=[]
    for when in month_ends(prices.index):
        ix=prices.index.get_loc(when)
        if ix+H>=len(prices):continue
        end=prices.index[ix+H]
        spy0=float(prices.at[when,"SPY"]);spy1=float(prices.at[end,"SPY"])
        if not np.isfinite([spy0,spy1]).all() or min(spy0,spy1)<=0:
            raise ValueError("Invalid benchmark at signal or maturity")
        for ticker in stocks:
            p0=float(prices.at[when,ticker])
            if not np.isfinite(p0) or p0<=0:continue
            vals={f:float(feature_panels[f].at[when,ticker]) for f in needed}
            if not np.isfinite(list(vals.values())).all():continue
            p1=float(prices.at[end,ticker])
            if not np.isfinite(p1) or p1<=0:
                raise ValueError(f"{when.date()} {ticker}: as-of eligible but future price missing; audit delisting")
            rows.append({"signal_date":when,"maturity_date":end,"ticker":ticker,
                         "actual":float(p1/p0-spy1/spy0),"features":vals})
    if not rows:
        raise ValueError("No mature, feature-complete monthly observations")
    return rows


def fit_ridge(x,y,alpha=ALPHA):
    if x.ndim!=2 or len(y)!=len(x) or len(y)<20:
        raise ValueError("Insufficient aligned training observations")
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1.)
    z=(x-mu)/sd
    beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return (mu,sd,beta,float(y.mean()))


def predict_ridge(model,x):
    mu,sd,beta,offset=model
    return (x-mu)/sd@beta+offset


def fit_logistic(x,y,alpha=ALPHA):
    """Deterministic penalized IRLS; target is future excess > 0."""
    if x.ndim!=2 or len(y)!=len(x) or len(y)<20:
        raise ValueError("Insufficient aligned training observations")
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1.)
    z=(x-mu)/sd
    z=np.column_stack([np.ones(len(z)),z])
    labels=(y>0).astype(float)
    coeff=np.zeros(z.shape[1]);coeff[0]=np.log((labels.mean()+1e-5)/(1-labels.mean()+1e-5))
    penalty=np.diag([0.]+[alpha]*(z.shape[1]-1))
    for _ in range(30):
        probability=1/(1+np.exp(-np.clip(z@coeff,-30,30)))
        weights=np.maximum(probability*(1-probability),1e-6)
        gradient=z.T@(labels-probability)-penalty@coeff
        hessian=z.T@(weights[:,None]*z)+penalty
        move=np.linalg.solve(hessian,gradient)
        # Damped Newton update for reproducibility and stability.
        coeff+=np.clip(move,-2,2)
        if np.max(np.abs(move))<1e-7:break
    return mu,sd,coeff


def predict_logistic(model,x):
    mu,sd,coeff=model
    z=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    return 1/(1+np.exp(-np.clip(z@coeff,-30,30)))


def train_and_predict(arm,past,current):
    objective,columns=ARMS[arm]
    x=np.array([[r["features"][f] for f in columns] for r in past],dtype=float)
    y=np.array([r["actual"] for r in past],dtype=float)
    now=np.array([[r["features"][f] for f in columns] for r in current],dtype=float)
    if objective=="logistic":
        return predict_logistic(fit_logistic(x,y),now)
    if objective=="rank":
        # Learn cross-sectional leadership, removing each signal month's
        # common return. The test score is only a relative rank, not a
        # forecast return or probability.
        bydate={}
        for j,r in enumerate(past):bydate.setdefault(r["signal_date"],[]).append(j)
        target=y.copy()
        for indices in bydate.values():
            target[indices]-=y[indices].mean()
        return predict_ridge(fit_ridge(x,target),now)
    return predict_ridge(fit_ridge(x,y),now)


def labels_for(arm,scores):
    objective,_=ARMS[arm]
    values=np.asarray(scores,dtype=float)
    if not np.isfinite(values).all():raise ValueError("Nonfinite forecasts")
    if objective=="logistic":
        return np.where(values>=.55,"BUY CANDIDATE",np.where(values<=.45,"AVOID CANDIDATE","HOLD / WATCH"))
    if objective=="rank":
        # With few tickers the upper/lower quintile may be too noisy.
        if len(values)<10:return np.array(["HOLD / WATCH"]*len(values))
        order=np.argsort(values,kind="stable")
        labels=np.array(["HOLD / WATCH"]*len(values),dtype=object)
        k=max(2,int(len(values)*.2))
        labels[order[:k]]="AVOID CANDIDATE"
        labels[order[-k:]]="BUY CANDIDATE"
        return labels
    return np.where(values>=.02,"BUY CANDIDATE",np.where(values<=-.02,"AVOID CANDIDATE","HOLD / WATCH"))


def per_month_stats(actual,predicted,labels,objective):
    s=pd.Series(predicted).rank()
    t=pd.Series(actual).rank()
    ic=float(s.corr(t)) if len(actual)>=10 and s.nunique()>1 and t.nunique()>1 else None
    if ic is not None and not np.isfinite(ic):ic=None
    order=np.argsort(predicted,kind="stable")
    k=max(2,len(actual)//5)
    spread=float(actual[order[-k:]].mean()-actual[order[:k]].mean()) if len(actual)>=10 else None
    result={"rank_ic":ic,"top_bottom_spread_pp":spread*100 if spread is not None else None,
            "direction_accuracy":float(np.mean((predicted>.5)==(actual>0))) if objective=="logistic" else (
                float(np.mean((predicted>0)==(actual>0))) if objective=="ridge" else None),
            "forecast_mae_pp":float(np.mean(np.abs(predicted-actual))*100) if objective=="ridge" else None,
            "zero_forecast_mae_pp":float(np.mean(np.abs(actual))*100),
            "classification_counts":dict(Counter(labels))}
    for name in LABELS:
        selected=actual[labels==name]
        result[name]={"n":len(selected),
                      "mean_excess_pp":float(selected.mean()*100) if len(selected) else None,
                      "positive_excess_fraction":float(np.mean(selected>0)) if len(selected) else None,
                      "correct_direction_fraction":(
                         float(np.mean(selected>0)) if name=="BUY CANDIDATE" and len(selected) else
                         float(np.mean(selected<0)) if name=="AVOID CANDIDATE" and len(selected) else None)}
    return result


def evaluate_rows(rows,split="validation",train_months=TRAIN_MONTHS,min_months=MIN_MONTHS):
    if split not in SPLITS or min_months<2 or train_months<min_months:
        raise ValueError("Invalid split/training settings")
    start,finish=SPLITS[split]
    dates=sorted({r["signal_date"] for r in rows})
    output={name:[] for name in ARMS}
    for date in dates:
        if str(date.date())<start or finish and str(date.date())>finish:continue
        current=[r for r in rows if r["signal_date"]==date]
        previous=[r for r in rows if r["signal_date"]<date and r["maturity_date"]<=date]
        mature_months=sorted({r["signal_date"] for r in previous})
        if len(mature_months)<min_months:continue
        permitted=set(mature_months[-train_months:])
        past=[r for r in previous if r["signal_date"] in permitted]
        actual=np.array([r["actual"] for r in current],dtype=float)
        for arm in ARMS:
            scores=train_and_predict(arm,past,current)
            labels=labels_for(arm,scores)
            if len(labels)!=len(current):raise ValueError("Prediction alignment failed")
            entry=per_month_stats(actual,np.asarray(scores,float),labels,ARMS[arm][0])
            entry.update({"signal_date":str(date.date()),
                          "maturity_date":str(current[0]["maturity_date"].date()),
                          "train_last_maturity_date":str(max(r["maturity_date"] for r in past).date()),
                          "training_months":len(permitted),"stocks":len(current)})
            if entry["train_last_maturity_date"]>entry["signal_date"]:
                raise ValueError("Future label leaked into training")
            output[arm].append(entry)
    if not any(output.values()):
        raise ValueError("No evaluation months after rolling training warmup")
    return output


def summarize(arms):
    def avg(xs):
        values=[x for x in xs if x is not None and np.isfinite(x)]
        return float(np.mean(values)) if values else None
    result={}
    for arm,months in arms.items():
        counts=Counter()
        for r in months:counts.update(r["classification_counts"])
        n=sum(counts.values())
        group={}
        for label in LABELS:
            # Each month is one unit in a month-level aggregate, and stock
            # counts are reported separately to expose unbalanced coverage.
            group[label]={
                "n":counts[label],
                "mean_monthly_excess_pp":avg(r[label]["mean_excess_pp"] for r in months),
                "mean_monthly_direction_hit":avg(r[label]["correct_direction_fraction"] for r in months),
            }
        result[arm]={
            "months":len(months),
            "stock_months":n,
            "mean_monthly_rank_ic":avg(r["rank_ic"] for r in months),
            "mean_monthly_top_bottom_spread_pp":avg(r["top_bottom_spread_pp"] for r in months),
            "mean_monthly_direction_accuracy":avg(r["direction_accuracy"] for r in months),
            "mean_monthly_forecast_mae_pp":avg(r["forecast_mae_pp"] for r in months),
            "mean_monthly_zero_baseline_mae_pp":avg(r["zero_forecast_mae_pp"] for r in months),
            "classifications":dict(counts),
            "rated_coverage_fraction":(counts["BUY CANDIDATE"]+counts["AVOID CANDIDATE"])/n if n else 0,
            "groups":group,
        }
    return result


def run(prices,split="validation"):
    frames=build_features(prices)
    rows=make_rows(prices,frames)
    arms=evaluate_rows(rows,split=split)
    return {
        "experiment_id":VERSION,
        "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
        "decision_authorized":False,
        "split":split,
        "label_horizon_sessions":H,
        "train_window_months":TRAIN_MONTHS,
        "min_training_months":MIN_MONTHS,
        "ridge_alpha":ALPHA,
        "candidate_rules":{"regression":"predicted excess >= +2pp / <= -2pp",
                           "logistic":"P(excess > 0) >=55% / <=45%; probabilities uncalibrated",
                           "ranking":"top/bottom 20% of eligible universe; no probability"},
        "arms":summarize(arms),
        "monthly":arms,
        "limitations":[
            "Retrospective universe and sectors; vendor adjusted prices not point-in-time audited",
            "Previously examined 2021+ is development evidence, NOT independent test",
            "As-of price features only; training labels fully mature by prediction time",
            "This creates new rolling experiments, NOT original V10 or published ridge artifacts",
            "Monthly 21-session labels may overlap consecutive calendar rebalance dates",
            "No portfolio simulation, rebalancing costs, slippage, or confidence calibration",
            "Decision thresholds preregistered for comparison, not fitted to returns",
            "No actionable investment recommendations",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--history",default="history")
    p.add_argument("--split",choices=tuple(SPLITS),default="validation")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    import backtest_v82 as bt
    sectors={r["ticker"]:r["sector"] for r in bt.read_master(a.master)
             if r["ticker"] not in {"NWE","CHRD","NCMI"}}
    if len(sectors)!=107 or len(set(sectors.values()))!=11:
        raise ValueError("Frozen experiment requires 107 symbols and 11 retrospective sectors")
    prices=bt.load_prices(a.history,["SPY"]+list(sectors))
    report=run(prices,split=a.split)
    report["source_master_sha256"]=hash_file(a.master)
    target=Path(a.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(json.dumps({
        "status":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
        "output":str(target),
        "experiment_id":VERSION,
        "split":a.split,
        "summary":report["arms"],
        "decision_authorized":False,
    },indent=2,allow_nan=False))


if __name__=="__main__":
    main()
