"""Significance tests for the result added after stats_tests.py was run: the switch-or-stay classifier (trained on
the test cache size) deciding from 5% shadows, 1% cache. Same tests as stats_tests.py (paired sign-flip
permutation test on the mean, 100,000 draws, seed 0; Wilcoxon signed-rank on non-zero differences), reported
before correction since this comparison was not in the original family of 39.

  python scripts/stats_extra.py --out results/real
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUTLIER = "msr:prxy_0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.out, "gate_switcher_summary_avg_r0.05.csv"))
    L = ["EXTRA TESTS (not in the Holm family of stats_tests.py; uncorrected)"]
    for f in (0.01, 0.05, 0.1):
        x = d[d["size"] == f].gate_same.values
        rng = np.random.default_rng(0)
        null = np.abs((rng.choice([-1, 1], size=(100_000, len(x))) * x).mean(axis=1))
        p_perm = float((null >= abs(x.mean())).mean())
        nz = x[x != 0]
        p_w = float(wilcoxon(nz).pvalue) if len(nz) > 0 else float("nan")
        wo = d[(d["size"] == f) & (d.trace != OUTLIER)].gate_same.mean()
        L.append(f"  classifier, 5% shadows, cache {f:.0%}: mean {x.mean():+.2f}% (w/o {OUTLIER} {wo:+.2f}%), "
                 f"permutation p = {p_perm:.3f}, Wilcoxon p = {p_w:.3f} ({len(nz)} non-zero)")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, "stats_extra.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
