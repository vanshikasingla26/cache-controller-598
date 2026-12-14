"""Paired tests on the 12M-request traces: history vs margin, backoff and persistence-weighted history vs history, persistence vs margin.

Per trace differences of the gain over default S3-FIFO (% of ARC's misses) from longer_traces_summary.csv; mean
difference, number of traces where the two rules differ, and a Wilcoxon signed-rank test on those traces
(uncorrected; 24 comparisons, so read p < 0.002 as surviving Bonferroni).

  python scripts/longer_tests.py --out results/real
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.out, "longer_traces_summary.csv"))
    L = ["PAIRED TESTS ON THE 21 TRACES WITH 12M REQUESTS (difference in gain over default S3-FIFO, % of ARC's misses; "
         "Wilcoxon signed-rank on traces where the rules differ, uncorrected, 24 tests)"]
    for f in sorted(d["size"].unique()):
        for e in ("exact", "shadow5"):
            g = d[(d["size"] == f) & (d.est == e)]
            for x, y in (("history", "margin"), ("backoff", "history"), ("persist", "history"), ("persist", "margin")):
                diff = (g[x] - g[y]).values
                nz = diff[np.abs(diff) > 1e-9]
                p = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
                L.append(f"  cache {f:.0%} {e:<7} {x} minus {y}: {diff.mean():+.2f} | differ on {len(nz)} | "
                         f"better/worse {int((nz > 0).sum())}/{int((nz < 0).sum())} | p {p:.3f}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, "longer_traces_tests.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
