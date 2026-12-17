"""Where the gap between the persistence rule and the switching ceiling goes, on the 92 new traces (fixed library).

Per trace and cache size, gain over default S3-FIFO in % of ARC's misses, windows 2..n:
  ceiling         best policy in every window, in hindsight (native_rates_master.csv)
  best static     best single policy for the trace, in hindsight
  free switching  decisions from exact per-window rates smoothed as the history rule does (EWMA 0.3), outcome the
                  chosen policy's continuous rate in the next window: a switch that costs nothing (free_switch_screen.py)
  rule            the persistence rule as run (5% shadows, real switches with carry; confirm_new_traces_raw_new_libmaster)
ceiling - free switching is lost to prediction (leads that do not last), free switching - rule to the cost of
switching, sampled shadows and the rule's caution.

  python scripts/gap_decomposition.py --out results/real
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.free_switch_screen import DEFAULT, plan  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.out, "native_rates_master.csv"))
    df = df[df.set == "new"]
    cf = pd.read_csv(os.path.join(a.out, "confirm_new_traces_raw_new_libmaster.csv"))
    cf["t"] = cf.source + ":" + cf.trace
    L = ["GAP DECOMPOSITION ON THE 92 NEW TRACES (fixed library). Gain over default S3-FIFO in % of ARC's misses, "
         "mean [95% CI]: ceiling | best static (hindsight) | free switching | rule as run"]
    for f in (0.01, 0.05, 0.1):
        rows = []
        for t, gt in df[np.isclose(df["size"], f)].groupby("trace"):
            nw = int(gt.nwin.iloc[0])
            R = gt.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
            c = cf[(cf.t == t) & np.isclose(cf["size"], f)]
            if len(R) < 17 or not len(c):
                continue
            c = c.iloc[0]
            arc, d = 1 - R.loc["ARC"].values[1:].mean(), 1 - R.loc[DEFAULT].values[1:].mean()
            ceil = 1 - R.values[:, 1:].max(axis=0).mean()
            stat = 1 - R.values[:, 1:].mean(axis=1).max()
            p = plan(R, list(R.index), 0.3)
            free = 1 - np.mean([R.loc[p[w]].iloc[w] for w in range(1, nw)])
            rule = 1 - np.mean([c[f"persist_s5_w{w + 1}"] for w in range(1, nw)])
            rows.append([(d - x) / arc * 100 for x in (ceil, stat, free, rule)])
        x = np.array(rows)
        cis = [boot(x[:, i]) for i in range(4)]
        L.append(f"  cache {f:.0%} ({len(x)} traces): " + " | ".join(
            f"{n} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for n, (m, lo, hi) in
            zip(("ceiling", "best static", "free switching", "rule"), cis)))
        L.append(f"    lost to prediction {cis[0][0] - cis[2][0]:.2f}; to switching cost, sampling and caution "
                 f"{cis[2][0] - cis[3][0]:.2f}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "gap_decomposition.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
