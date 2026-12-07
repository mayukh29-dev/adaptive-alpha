"""AA-QMR-001 paired historical monthly diagnostics, not independent validation.

For the preserved V10 rolling-60 Momentum, Recovery and Hybrid monthly CSVs.
Pairwise monthly net return differences on exactly aligned dates, with
illustrative moving-block resampling to reveal concentration/uncertainty.

IMPORTANT: 2023+ has been consulted repeatedly. Bootstrap intervals from
consulted data do NOT establish a genuine holdout or an investable edge.
No changes to V10 models, snapshots, or original monthly data.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
try:
    from .aa_qmr_001_compare import BASELINES,ARMS,load_arm,ensure_aligned
except ImportError:
    from aa_qmr_001_compare import BASELINES,ARMS,load_arm,ensure_aligned

PAIRS=[
    ("original_recovery_v10","original_momentum"),
    ("original_recovery_v10","original_hybrid"),
    ("original_momentum","original_hybrid"),
]

def block_bootstrap_mean(values, *, seed=2026, block_months=3, trials=2000):
    """Percentile band for sample monthly mean, using circular blocks."""
    vals=np.asarray(values,dtype=float)
    n=len(vals)
    if n<2 or block_months<1 or block_months>n or trials<100:
        raise ValueError("Insufficient observations or invalid resampling parameters")
    if not np.isfinite(vals).all():raise ValueError("Non-finite returns")
    rng=np.random.default_rng(seed)
    count=int(np.ceil(n/block_months))
    means=np.empty(trials)
    for j in range(trials):
        starts=rng.integers(0,n,size=count)
        selection=np.concatenate([(start+np.arange(block_months))%n for start in starts])[:n]
        means[j]=vals[selection].mean()
    return [float(x) for x in np.quantile(means,[.025,.975])]

def diagnostics(frames):
    ensure_aligned(frames)
    n=len(next(iter(frames.values())))
    if n<6:raise ValueError("Require at least six matched months")
    out={}
    for a,b in PAIRS:
        diff=frames[a].net_comparable.to_numpy()-frames[b].net_comparable.to_numpy()
        monthly=diff*100
        ordered=np.argsort(np.abs(monthly))[::-1]
        # Sum of differences, not a return contribution or causal attribution.
        out[f"{a}_minus_{b}"]={
            "months":n,
            "mean_monthly_net_difference_pp":float(monthly.mean()),
            "median_monthly_net_difference_pp":float(np.median(monthly)),
            "fraction_months_a_ahead":float(np.mean(monthly>0)),
            "three_month_block_bootstrap_95pct_exploratory_pp":
                block_bootstrap_mean(monthly),
            "largest_absolute_difference_months":[
                {"signal_date":str(frames[a].signal_date.iloc[int(i)].date()),
                 "a_minus_b_pp":float(monthly[int(i)])}
                for i in ordered[:min(5,n)]
            ],
        }
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--cost-bps",type=float,default=25.0)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    folder=Path(args.source)
    ev=json.loads((folder/"evaluation.json").read_text(encoding="utf-8"))
    source_cost=ev.get("cost_bps")
    if type(source_cost) not in (float,int) or not math.isfinite(source_cost) or source_cost<0:
        raise ValueError("Unverified original return cost assumption")
    frames={name:load_arm(folder/ARMS[name],float(source_cost),args.cost_bps,args.split)
            for name in BASELINES}
    out={
        "experiment_id":"AA-QMR-001",
        "split":args.split,
        "evidence_class":"DEVELOPMENT_ONLY_PREVIOUSLY_CONSULTED",
        "cost_bps":args.cost_bps,
        "pairwise":diagnostics(frames),
        "warnings":[
            "Bootstrap bands are exploratory on previously consulted data, not a fresh holdout",
            "A pairwise difference does not establish investability or independence",
            "Simple cost repricing does not model market impact or realistic fills",
            "Risk and fundamental challengers are not fitted or enabled here",
        ],
    }
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream:
        json.dump(out,stream,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
