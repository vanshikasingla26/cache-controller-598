"""Average the simulated outcome of plans that use a randomized policy (CACHEUS, LHD, LeCaR) over 5 runs.

A plan is executed with carry mechanics (s3fifo_tuning.run_plan). When it serves a window with a randomized
policy, one execution is one random draw: at a 1% cache CACHEUS varies by 10 to 14 hit-rate points per window
between runs on msr:prxy_0, which moves a 38-trace mean by close to a percent. Deterministic plans are left alone.
For the tuning table (hybrid, policy switching) and the margin rule, each plan that contains a randomized policy is
executed --runs times (the stored execution counts as the first) and its per-window hit rates are replaced by the
mean. Identical plans on the same trace share executions. Summaries are then rebuilt.

  python -u scripts/average_plans.py --fraction 0.01 --out results/real
"""
import argparse
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, run_plan, summarize  # noqa: E402
from scripts.cost_aware_switcher import paths  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr = f"{a.fraction:g}"
    tp = os.path.join(a.out, f"s3fifo_tuning_raw_avg_f{fr}.csv")
    mp = os.path.join(a.out, f"margin_switcher_raw_avg_f{fr}.csv")
    tun, mg = pd.read_csv(tp), pd.read_csv(mp)
    jobs = [(tun, i, k) for k in ("hybrid", "polswitch") for i in tun.index] + [(mg, i, "margin") for i in mg.index]
    P, T0, memo, ids_of = paths(), time.time(), {}, {}
    if "runs_averaged" not in mg.columns:
        mg["runs_averaged"] = 1
    for k in ("hybrid", "polswitch"):
        if f"{k}_runs" not in tun.columns:
            tun[f"{k}_runs"] = 1
    for d, i, k in jobs:
        plan = d.loc[i, "plan" if k == "margin" else f"{k}_plan"]
        runs_col = "runs_averaged" if k == "margin" else f"{k}_runs"
        if not any(r in plan.split(">") for r in RAND) or d.loc[i, runs_col] >= a.runs:
            continue
        t = d.loc[i, "trace"]
        key = (t, plan)
        if key not in memo:
            if t not in ids_of:
                ids_of.clear()
                ids_of[t] = read_records(P[t], W * NWIN)["id"].tolist()
            cap = int(tun.set_index("trace").loc[t, "capacity"])
            first = np.array([d.loc[i, f"{k}_w{w + 1}"] for w in range(NWIN)])
            memo[key] = np.mean([first] + [run_plan(lcs, ids_of[t], cap, plan.split(">")) for _ in range(a.runs - 1)], axis=0)
            print(f"  {t} {k}: {plan} ({(time.time() - T0) / 60:.1f} min)", flush=True)
        for w in range(NWIN):
            d.loc[i, f"{k}_w{w + 1}"] = memo[key][w]
        d.loc[i, runs_col] = a.runs
    tun.to_csv(tp, index=False)
    mg.to_csv(mp, index=False)
    summarize(tun, SimpleNamespace(out=a.out, fraction=a.fraction), sfx="_avg")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "margin_switcher.py"),
                    "--fraction", str(a.fraction), "--rates", "_avg", "--out", a.out], check=True)


if __name__ == "__main__":
    main()
