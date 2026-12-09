"""Re-choose the reactive plans of the S3-FIFO tuning table from corrected rates (after fix_random_rates.py).

Policy switching (9 policies, start on ARC, next window = last window's best) and the hybrid (all 17 candidates)
were planned from per-window rates in which CACHEUS, LHD and LeCaR were differenced across independent prefix
runs. Here both plans are re-chosen from s3fifo_tuning_raw_avg_f{fr}.csv; a plan that did not change keeps its
simulated hit rates, a plan that changed is simulated again with the same carry mechanics (run_plan). Re-tuning
S3-FIFO only uses deterministic settings and is unchanged. The switching-cost measurements in switching_raw are
left alone: they measure what a switch costs, which does not depend on why the plan switched. Updates the
polswitch/hybrid columns of s3fifo_tuning_raw_avg_f{fr}.csv and writes s3fifo_tuning_summary_avg_f{fr}.

  python -u scripts/rerun_reactive.py --fraction 0.1 --out results/real
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import POL  # noqa: E402
from scripts.s3fifo_tuning import NWIN, SETTINGS, W, run_plan, summarize  # noqa: E402
from scripts.cost_aware_switcher import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr = f"{a.fraction:g}"
    p = os.path.join(a.out, f"s3fifo_tuning_raw_avg_f{fr}.csv")
    d = pd.read_csv(p)
    sw = pd.read_csv(os.path.join(a.out, f"switching_raw_f{fr}.csv")).set_index("trace")
    P, T0, changed = paths(), time.time(), {"polswitch": 0, "hybrid": 0}
    every = list(SETTINGS) + POL
    if "polswitch_plan" not in d.columns:
        d["polswitch_plan"] = [sw.loc[t, "plan"] for t in d.trace]
    for i, r in d.iterrows():
        cont = {c: [r[f"cont_{c}_w{w + 1}"] for w in range(NWIN)] for c in every}
        ids = None
        for k, cands in (("polswitch", POL), ("hybrid", every)):
            plan = ["ARC"] + [max(cands, key=lambda c: cont[c][w - 1]) for w in range(1, NWIN)]
            if ">".join(plan) == r[f"{k}_plan"]:
                continue
            ids = ids or read_records(P[r.trace], W * NWIN)["id"].tolist()
            hr = run_plan(lcs, ids, int(r.capacity), plan)
            d.loc[i, f"{k}_plan"] = ">".join(plan)
            for w in range(NWIN):
                d.loc[i, f"{k}_w{w + 1}"] = hr[w]
            changed[k] += 1
        if ids is not None:
            print(f"  {r.trace} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    d.to_csv(p, index=False)
    print(f"cache {fr}: plans changed {changed} of {len(d)} traces")
    summarize(d, SimpleNamespace(out=a.out, fraction=a.fraction), sfx="_avg")


if __name__ == "__main__":
    main()
