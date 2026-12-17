"""Screen: how much would switching gain if it cost nothing?

A switch between whole policies pays a warm-up cost. Re-tuning a parameter of the running policy in place (for
example S3-FIFO's small-queue share) would cost much less. Before building such a mechanism, this bounds what it
could give: decisions from exact per-window rates (smoothed as in the history rule: EWMA 0.3, or the last window
only), and the outcome taken as the chosen candidate's continuous hit rate in the next window, i.e. a switch that
costs nothing. Candidate sets: all 17 policies, and the 8 S3-FIFO settings only (what in-place tuning could switch
between). All block traces of native_rates_master.csv (fixed library). Gain over default S3-FIFO in % of ARC's misses.

  python scripts/free_switch_screen.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

DEFAULT = "S3FIFO(s=0.1,t=2)"


def plan(R, cands, alpha):
    nw = R.shape[1]
    sm = None
    out = [DEFAULT]
    for w in range(1, nw):
        x = R.loc[cands].iloc[:, w - 1]
        sm = x if sm is None or alpha is None else alpha * x + (1 - alpha) * sm
        out.append(sm.idxmax())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.out, "native_rates_master.csv"))
    df = df[df.set != "beyond"]
    L = ["FREE-SWITCH SCREEN (exact rates, no switching cost, fixed library, block traces). Gain over default S3-FIFO "
         "in % of ARC's misses, mean [95% CI]"]
    for f in (0.01, 0.05, 0.1):
        g = df[np.isclose(df["size"], f)]
        res = {}
        for t, gt in g.groupby("trace"):
            nw = int(gt.nwin.iloc[0])
            R = gt.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
            if len(R) < 17:
                continue
            s3 = [c for c in R.index if c.startswith("S3FIFO(")]
            arc = 1 - R.loc["ARC"].values[1:].mean()
            d = 1 - R.loc[DEFAULT].values[1:].mean()
            for lab, cands in (("all17", list(R.index)), ("s3fifo8", s3)):
                for al, an in ((None, "last"), (0.3, "ewma0.3")):
                    p = plan(R, cands, al)
                    m = 1 - np.mean([R.loc[p[w]].iloc[w] for w in range(1, nw)])
                    res.setdefault(f"{lab} {an}", []).append((d - m) / arc * 100)
            for lab, cands in (("all17", list(R.index)), ("s3fifo8", s3)):
                best = 1 - R.loc[cands].values[:, 1:].max(axis=0).mean()
                res.setdefault(f"{lab} ceiling", []).append((d - best) / arc * 100)
        L.append(f"  cache {f:.0%} ({len(res['all17 last'])} traces)")
        for k, v in res.items():
            m, lo, hi = boot(np.array(v))
            L.append(f"    {k:<18} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "free_switch_screen.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
