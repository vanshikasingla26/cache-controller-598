"""Adaptive S3-FIFO (in-place re-tuning) against the persistence rule (switching whole policies), per trace, on the
92 new traces (fixed library). Each gain is over static S3-FIFO(0.1,2) in its own implementation (they differ by under
0.03 hit-rate points on spot checks), in % of ARC's misses. Wilcoxon signed-rank on the paired differences, and the
per-trace maximum of the two as a bound for a controller that could tell in advance which one to use.

  python scripts/adaptive_vs_switching.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    ad = pd.read_csv(os.path.join(a.out, "adaptive_s3fifo_test_raw.csv"))
    cf = pd.read_csv(os.path.join(a.out, "confirm_new_traces_raw_new_libmaster.csv"))
    m = ad.merge(cf, left_on=["trace", "size"], right_on=["file", "size"], suffixes=("", "_c"))
    L = ["ADAPTIVE S3-FIFO VS SWITCHING POLICIES (persistence rule), 92 new traces, fixed library; gains in % of ARC's misses"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        A, S = [], []
        for _, r in g.iterrows():
            ws = range(1, int(r.nwin))
            arc = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
            A.append((np.mean([1 - r[f"static_w{w + 1}"] for w in ws]) - np.mean([1 - r[f"adaptive_w{w + 1}"] for w in ws])) / arc * 100)
            S.append((np.mean([1 - r[f"default_w{w + 1}"] for w in ws]) - np.mean([1 - r[f"persist_s5_w{w + 1}"] for w in ws])) / arc * 100)
        A, S = np.array(A), np.array(S)
        d = A - S
        nz = d[np.abs(d) > 1e-9]
        L.append(f"  cache {f:.0%} ({len(g)} traces): adaptive {A.mean():+.2f}% | switching {S.mean():+.2f}% | adaptive "
                 f"minus switching {d.mean():+.2f} [{boot(d)[1]:+.2f}, {boot(d)[2]:+.2f}] ({int((nz > 0).sum())}/"
                 f"{int((nz < 0).sum())}, Wilcoxon p {wilcoxon(nz).pvalue:.3f}) | per-trace best of the two "
                 f"{np.maximum(A, S).mean():+.2f}% | adaptive loses more than 1% on {int((A < -1).sum())} traces, switching "
                 f"on {int((S < -1).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "adaptive_vs_switching.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
