"""Replace the per-window rates of the randomized policies with continuous-run averages.

switching.py and s3fifo_tuning.py compute per-window hit rates by running growing prefixes (500k, 1M, ... 3M
requests) as separate simulations and differencing the cumulative hits. That is exact for deterministic policies.
CACHEUS, LHD and LeCaR are randomized in libCacheSim and the binding exposes no seed, so every prefix is an
independent draw and the difference amplifies the run-to-run noise (some windows come out below 0 or above 1).

This script writes s3fifo_tuning_raw_avg_f{fr}.csv and switching_raw_avg_f{fr}.csv: copies of the originals where the cont_ columns of
the three randomized policies are replaced by the mean of 5 continuous per-request runs from seed_average.py
(cached in --tmp). Simulated plan outcomes (margin rule, learned switcher, re-tuning) are untouched: those were
produced by actually running the plan, not by differencing prefixes.

  python scripts/fix_random_rates.py --out results/real --tmp /tmp/seeds
"""
import argparse
import os

import numpy as np
import pandas as pd

RAND = ["Cacheus", "LHD", "LeCaR"]
NWIN = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tmp", default="/tmp/seeds")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    for fr, base in [(fr, b) for fr in ("0.01", "0.05", "0.1") for b in ("s3fifo_tuning_raw", "switching_raw")]:
        d = pd.read_csv(os.path.join(a.out, f"{base}_f{fr}.csv"))
        bad = 0
        for i, r in d.iterrows():
            z = np.load(os.path.join(a.tmp, f"{r.trace.replace(':', '_')}_f{fr}_r{a.runs}.npz"))
            for c in RAND:
                cols = [f"cont_{c}_w{w + 1}" for w in range(NWIN)]
                bad += int(((d.loc[i, cols] < 0) | (d.loc[i, cols] > 1)).sum())
                d.loc[i, cols] = z[c].mean(axis=0)
        d.to_csv(os.path.join(a.out, f"{base}_avg_f{fr}.csv"), index=False)
        print(f"{base} cache {fr}: replaced {len(d) * len(RAND) * NWIN} window rates ({bad} were outside [0, 1])")


if __name__ == "__main__":
    main()
