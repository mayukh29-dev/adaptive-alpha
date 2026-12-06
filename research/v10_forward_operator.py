"""Operator-controlled forward snapshot runner.

Default mode is read-only preflight. --record is an explicitly requested
operation and only runs snapshot after the full preflight is READY.
No automatic data refresh, scheduling, trading, or external timestamping.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_pair(py, preflight, forward, history, master, ledger, record=False):
    common=["--history",str(history),"--master",str(master),
            "--ledger",str(ledger)]
    check=[py,str(preflight),*common]
    check_result=subprocess.run(check,check=False)
    if check_result.returncode:
        raise RuntimeError(f"Full preflight blocked (exit {check_result.returncode}); "
                           "snapshot not attempted")
    if not record:
        return "PREFLIGHT_PASSED_NO_SNAPSHOT"
    result=subprocess.run([py,str(forward),"snapshot",*common],check=False)
    if result.returncode:
        raise RuntimeError(f"Snapshot failed (exit {result.returncode}); "
                           "inspect whether any partial output exists")
    return "SNAPSHOT_COMMAND_COMPLETED"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="forward_history_provisional")
    p.add_argument("--master",default="data/master_110.csv")
    p.add_argument("--ledger",default="v10_forward_ledger")
    p.add_argument("--record",action="store_true",
                   help="Explicitly allow write-once snapshot after passing full preflight")
    args=p.parse_args()
    base=Path(__file__).resolve().parent
    outcome=run_pair(sys.executable,base/"v10_snapshot_preflight.py",
                     base/"v10_forward.py",args.history,args.master,args.ledger,
                     record=args.record)
    print(outcome)


if __name__=="__main__":
    main()
