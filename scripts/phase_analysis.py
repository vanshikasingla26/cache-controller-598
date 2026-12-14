"""Early versus late windows of the 12M-request traces.

Over the first 3M requests the history and persistence rules gain nothing at 5% and 10% caches, even with 12 or 24
shorter windows (longer_traces_summary_3M_w250k / _w125k), while over 12M requests they gain at 5%. This checks
whether the difference is the part of the trace: the same executed plans of the 12M runs (longer_traces_summary.csv
and longer_traces_plans.csv) are scored separately on windows 2-6 (the first 3M requests) and on windows 7-24, and
the lead persistence slope of break_even.py is computed on the same two parts.

  python scripts/phase_analysis.py --out results/real
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import CANDS, DEFAULT  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
NW = 24
RULES = ("margin", "history", "persist")
PARTS = {"windows 2-6": range(1, 6), "windows 7-24": range(6, NW)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    raw = pd.read_csv(os.path.join(o, "longer_traces_raw.csv")).copy()
    plans = pd.read_csv(os.path.join(o, "longer_traces_plans.csv"))
    memo = {(r.trace, round(r.size, 4), r.plan): np.array([getattr(r, f"w{w + 1}") for w in range(NW)])
            for r in plans.itertuples()}
    summ = pd.read_csv(os.path.join(o, "longer_traces_summary.csv"))
    L = ["EARLY VS LATE WINDOWS OF THE 12M-REQUEST TRACES (21 traces). Gain over default S3-FIFO in % of ARC's misses "
         "on each part, same executed plans; persistence slope of next-window lead on lead (exact rates)."]
    for f in (0.01, 0.05, 0.1):
        R = raw[np.isclose(raw["size"], f)].set_index("trace")
        L.append(f"  cache {f:.0%}")
        for part, ws in PARTS.items():
            x, y = [], []
            for t, r in R.iterrows():
                rates = {c: np.array([r[f"x_{c}_w{w + 1}"] for w in range(NW)]) for c in CANDS}
                for w in ws:
                    best = max(CANDS, key=lambda c: rates[c][w - 1])
                    if best != DEFAULT and w < NW:
                        x.append(rates[best][w - 1] - rates[DEFAULT][w - 1])
                        y.append(rates[best][w] - rates[DEFAULT][w])
            slope = np.polyfit(x, y, 1)[0]
            line = f"    {part:<13} persistence slope {slope:+.2f} |"
            for e in ("exact", "shadow5"):
                g = summ[np.isclose(summ["size"], f) & (summ.est == e)]
                for k in RULES:
                    v = []
                    for _, s in g.iterrows():
                        rr = R.loc[s.trace]
                        hr = memo.get((s.trace, round(f, 4), s[f"{k}_plan"]))
                        if hr is None:   # all-default plan
                            hr = np.array([rr[f"x_{DEFAULT}_w{w + 1}"] for w in range(NW)])
                        ix = list(ws)
                        arc = np.mean([1 - rr[f"x_ARC_w{w + 1}"] for w in ix])
                        dflt = np.mean([1 - rr[f"x_{DEFAULT}_w{w + 1}"] for w in ix])
                        v.append((dflt - np.mean(1 - hr[ix])) / arc * 100)
                    m, lo, hi = boot(np.array(v))
                    line += f" {e} {k} {m:+.2f} [{lo:+.2f}, {hi:+.2f}];"
            L.append(line)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "phase_analysis.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
