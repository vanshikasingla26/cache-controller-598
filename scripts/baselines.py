"""Baselines a practitioner would try instead of switching, on the 92 new traces (fixed library).

From native_rates_master.csv (each policy alone) and confirm_new_traces_raw_new_libmaster.csv (the controller):
  ARC, LeCaR, CACHEUS     the adaptive policies already in the candidate set, run alone
  tuned-once              the single policy with the best mean gain on our 38 study traces at that cache size,
                          then used unchanged on the new traces (what tuning on your own traces once would give)
  best static (oracle)    the best single policy per trace in hindsight (not achievable; an upper bound for tuning)
  margin, persistence     the switching rules, 5% shadows, frozen settings
Gain over default S3-FIFO in % of ARC's misses, windows 2..n, mean [95% CI].

  python scripts/baselines.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

DEFAULT = "S3FIFO(s=0.1,t=2)"


def gain(r, arc, dflt):
    return (np.mean(1 - dflt) - np.mean(1 - r)) / np.mean(1 - arc) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    nr = pd.read_csv(os.path.join(a.out, "native_rates_master.csv"))
    study = set(pd.read_csv(os.path.join(a.out, "s3fifo_tuning_raw_avg_f0.01.csv")).trace)
    cf = pd.read_csv(os.path.join(a.out, "confirm_new_traces_raw_new_libmaster.csv"))
    cf["trace"] = cf.source + ":" + cf.trace
    L = ["BASELINES ON THE 92 NEW TRACES (fixed library). Gain over default S3-FIFO in % of ARC's misses, mean [95% CI]"]
    for f in (0.01, 0.05, 0.1):
        g = nr[np.isclose(nr["size"], f)]
        mats = {}
        for t, gt in g.groupby("trace"):
            nw = int(gt.nwin.iloc[0])
            R = gt.set_index("cand")[[f"w{w + 1}" for w in range(1, nw)]].astype(float)
            if len(R) == 17:
                mats[t] = (R, gt.set.iloc[0])
        st = [t for t, (R, s) in mats.items() if s == "study" and t in study]
        sg = {c: np.mean([gain(mats[t][0].loc[c].values, mats[t][0].loc["ARC"].values, mats[t][0].loc[DEFAULT].values)
                          for t in st]) for c in mats[st[0]][0].index}
        tuned = max(sg, key=sg.get)
        new = [t for t, (R, s) in mats.items() if s == "new"]
        res = {k: [] for k in ("ARC", "LeCaR", "Cacheus", f"tuned-once ({tuned})", "best static (oracle)")}
        for t in new:
            R = mats[t][0]
            arc, d = R.loc["ARC"].values, R.loc[DEFAULT].values
            for c in ("ARC", "LeCaR", "Cacheus"):
                res[c].append(gain(R.loc[c].values, arc, d))
            res[f"tuned-once ({tuned})"].append(gain(R.loc[tuned].values, arc, d))
            res["best static (oracle)"].append(max(gain(R.loc[c].values, arc, d) for c in R.index))
        cc = cf[np.isclose(cf["size"], f)]
        for k in ("margin_s5", "persist_s5"):
            res[k] = [gain(np.array([r[f"{k}_w{w + 1}"] for w in range(1, int(r.nwin))]),
                           np.array([r[f"ARC_w{w + 1}"] for w in range(1, int(r.nwin))]),
                           np.array([r[f"default_w{w + 1}"] for w in range(1, int(r.nwin))])) for _, r in cc.iterrows()]
        L.append(f"  cache {f:.0%} ({len(new)} traces; tuned-once picked {tuned}, +{sg[tuned]:.2f}% on the study traces)")
        for k, v in res.items():
            m, lo, hi = boot(np.array(v))
            L.append(f"    {k:<36} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | better/worse {int((np.array(v) > 1e-9).sum())}/"
                     f"{int((np.array(v) < -1e-9).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "baselines.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
