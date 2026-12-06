"""Offline model-parity audit for frozen V10 Recovery research versus forward engine.

No snapshot files, no future signals, no trades. Uses a historical signal date
with at least 21 later sessions to compare independently replayed V10
walk-forward training observations to forward training and predicted names.
Only forward feature calculation is shared with original V10 code.

This is an implementation consistency test, not out-of-sample validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def reference_training(prices, panel, sectors, signal_date, v10):
    """Reconstruct original V10 all_rows from dates available through asof.

    V10 sees earlier signal dates with a subsequent rebalance. Labels mature
    21 sessions after their original signal. The original rolling cutoff
    checks *signal_date*, not maturity date.
    """
    month_ends=[pd.Timestamp(x) for x in v10.bt.month_end_signal_dates(prices.index)
                if x>=prices.index[v10.WARMUP] and x<=signal_date]
    signal_date=pd.Timestamp(signal_date)
    if signal_date not in month_ends:
        raise ValueError("Reference date must be historical month-end")
    signals=month_ends[:-1]
    union=set(sum(v10.MODELS.values(),[])+list(v10.BASELINES.values()))
    past=[]
    for date in signals:
        i=prices.index.get_loc(date)
        if i+v10.H>=len(prices):
            continue
        maturity=prices.index[i+v10.H]
        p0=prices.loc[date];p1=prices.loc[maturity]
        spy0=float(p0["SPY"]);spy1=float(p1["SPY"])
        if not all(np.isfinite(q) and q>0 for q in (spy0,spy1)):
            raise ValueError(f"SPY invalid at {date.date()}")
        for ticker in sectors:
            a=float(p0[ticker])
            if not np.isfinite(a) or a<=0:
                continue
            vals={name:float(panel[name].at[date,ticker]) for name in union}
            if not all(np.isfinite(v) for v in vals.values()):
                continue
            b=float(p1[ticker])
            if not np.isfinite(b) or b<=0:
                raise ValueError(f"Missing future return for historically eligible {ticker} at {date.date()}")
            past.append((date,maturity,ticker,vals,b/a-spy1/spy0))
    cutoff=signal_date-pd.DateOffset(months=60)
    mature=[r for r in past if r[1]<=signal_date and r[0]>=cutoff]
    if len(set(r[0] for r in mature))<24:
        raise ValueError("Insufficient reference training months")
    names=v10.MODELS["recovery"]
    x=np.asarray([[r[3][c] for c in names] for r in mature])
    y=np.asarray([r[4] for r in mature])
    return mature,x,y


def audit(prices, sectors, signal_date, atol=1e-9):
    import v10_walkforward as v10
    import v10_forward as fw
    when=pd.Timestamp(signal_date)
    if when not in prices.index:
        raise ValueError("Signal date absent")
    if when!=when+pd.offsets.BMonthEnd(0):
        raise ValueError("Use a business-month-end historical signal date")
    if prices.index.get_loc(when)+v10.H>=len(prices):
        raise ValueError("Need at least 21 later trading sessions for reference check")
    panel=prices.loc[:when].copy()
    source_features=v10.features_for_panel(prices,sectors)
    sliced_features=v10.features_for_panel(panel,sectors)
    # All features on the signal date must be unchanged by subsequent data.
    for field in v10.MODELS["recovery"]:
        a=source_features[field].loc[when]
        b=sliced_features[field].loc[when]
        if not np.allclose(a,b,equal_nan=True,atol=atol,rtol=0):
            raise AssertionError(f"Future data affects recovery feature {field}")
    x_ref,y_ref_count= None,None
    reference,ref_x,ref_y=reference_training(prices,source_features,sectors,when,v10)
    fwd_x,fwd_y,training_months=fw.monthly_training_examples(
        panel,sliced_features,sectors,when)
    # Original all_rows follows master ticker order, forward has grouped sector
    # order. Compare a sorted multiset of feature+outcome tuples rather than row order.
    def ordered(x,y):
        return sorted(tuple(np.round(np.r_[row,label],12)) for row,label in zip(x,y))
    reference_rows=ordered(ref_x,ref_y)
    forward_rows=ordered(fwd_x,fwd_y)
    if len(reference_rows)!=len(forward_rows):
        raise AssertionError(f"Training sample counts differ: V10 {len(reference_rows)}, "
                             f"forward {len(forward_rows)}")
    if reference_rows!=forward_rows:
        raise AssertionError("V10 vs forward training rows differ")
    model_reference=v10.model_fit(ref_x,ref_y,alpha=fw.ALPHA)
    model_forward=v10.model_fit(fwd_x,fwd_y,alpha=fw.ALPHA)
    for i,(a,b) in enumerate(zip(model_reference,model_forward)):
        if not np.allclose(a,b,atol=atol,rtol=0):
            raise AssertionError(f"Model parameter component {i} differs")

    # Source reference scores use the original eligible-stock rule exactly.
    union=set(sum(v10.MODELS.values(),[])+list(v10.BASELINES.values()))
    ref_scores={}
    for ticker in sectors:
        price=float(prices.at[when,ticker])
        if not np.isfinite(price) or price<=0:continue
        allvals={f:float(source_features[f].at[when,ticker]) for f in union}
        if not all(np.isfinite(v) for v in allvals.values()):continue
        values=np.asarray([[allvals[f] for f in v10.MODELS["recovery"]]])
        ref_scores[ticker]=float(v10.model_predict(model_reference,values)[0])
    forward_groups=fw.eligibility(sliced_features,panel,sectors,when)
    forward_scores={}
    for stocks in forward_groups.values():
        for ticker,values in stocks:
            row=np.asarray([[values[f] for f in fw.FEATURES]])
            forward_scores[ticker]=float(v10.model_predict(model_forward,row)[0])
    if set(ref_scores)!=set(forward_scores):
        raise AssertionError("Forward and original eligibility differs")
    diffs=[abs(ref_scores[t]-forward_scores[t]) for t in ref_scores]
    if max(diffs,default=0)>atol:
        raise AssertionError(f"Prediction parity failure: {max(diffs)}")
    def chosen(scores):
        return sorted(t for sector in set(sectors.values())
            for t in sorted((t for t in scores if sectors[t]==sector),
                            key=lambda t:(-scores[t],t))[:fw.TOP_PER_SECTOR])
    ref_selected=chosen(ref_scores)
    forward_selected=chosen(forward_scores)
    if ref_selected!=forward_selected:
        raise AssertionError("Selected portfolio holdings differ")
    return {
        "status":"PASS_REFERENCE_IMPLEMENTATION_PARITY",
        "historical_signal_date":str(when.date()),
        "source":"V10 original feature and training replay versus frozen forward helpers",
        "training_months":training_months,
        "training_rows":len(ref_x),
        "eligible_stocks":len(ref_scores),
        "selected_stocks":len(ref_selected),
        "max_abs_prediction_gap":max(diffs,default=0),
        "selected_tickers":ref_selected,
        "warnings":[
            "Implementation parity does not verify price accuracy or predictive skill",
            "Historical test date is never a newly observed forward signal",
            "Training and scoring use retrospectively chosen universe and sectors",
        ],
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="forward_history_provisional")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--asof",default="2026-10-30")
    p.add_argument("--output",default="v10_parity_audit.json")
    args=p.parse_args()
    import backtest_v82 as bt
    import v10_forward as fw
    sectors={r["ticker"]:r["sector"] for r in bt.read_master(args.master)
             if r["ticker"] not in fw.EXCLUSIONS}
    prices=bt.load_prices(args.history,["SPY"]+list(sectors))
    result=audit(prices,sectors,args.asof)
    target=Path(args.output)
    if target.exists():
        raise FileExistsError(f"Audit report already exists: {target}")
    target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
