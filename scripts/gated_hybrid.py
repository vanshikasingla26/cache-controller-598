"""Choosing per trace, from its start, between in-place tuning alone and in-place tuning plus family switches.

The hybrid controller (in-place tuning + persistent family switches) wins on some traces and loses badly on others.
Here a gate decides per trace after the first K = 6 windows: run the hybrid if the gradient-boosted model of
scripts/persistence_prediction.py (features + early persistence, trained on the study traces only) predicts that
whole-policy switching gains more than 0 on the rest of the trace, otherwise in-place tuning alone (15-setting grid).
All runs use the libCacheSim-compatible S3-FIFO. Scored on windows K+1..n of the new traces, so the gate never sees
the requests it is judged on. Gain over static S3-FIFO(0.1,2), % of ARC's misses.
Output: results/real/gated_hybrid.txt

  python scripts/gated_hybrid.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.persistence_prediction import build, model  # noqa: E402
from scripts.early_persistence import K  # noqa: E402

R = "results/real"


def main():
    df = build()
    fcols = [c for c in df.columns if c not in ("set", "source", "path", "gain", "early")] + ["early"]
    st, nw = df[df.set == "study"], df[df.set == "new"].copy()
    nw["pred"] = model().fit(st[fcols], st.gain).predict(nw[fcols])
    ad = pd.read_csv(os.path.join(R, "adaptive_s3fifo_test_raw_wide_lcs.csv"))
    hy = pd.read_csv(os.path.join(R, "hybrid_raw_lcs.csv"))
    hy["key"] = hy.trace
    ad["path"] = ad.trace
    ad["key"] = ad.trace
    for d in (ad, hy, nw):
        d["size"] = d["size"].round(4)
    m = ad.merge(hy[["key", "size"] + [c for c in hy.columns if c.startswith("hybrid_w")]], on=["key", "size"])
    m = m.merge(nw[["path", "size", "pred"]], on=["path", "size"])
    L = [f"GATED HYBRID on the new traces ({m.key.nunique()} traces with all runs and more than {K + 2} windows), windows "
         f"{K + 1}..n. Gain over static S3-FIFO in % of ARC's misses: mean [95% CI] | losses over 1%"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        res = {"in-place only": [], "hybrid always": [], "gated": []}
        for _, r in g.iterrows():
            ws = range(K, int(r.nwin))
            miss = lambda k: np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
            arc, base = miss("ARC"), miss("static")
            a_, h_ = (base - miss("adaptive")) / arc * 100, (base - miss("hybrid")) / arc * 100
            res["in-place only"].append(a_); res["hybrid always"].append(h_)
            res["gated"].append(h_ if r.pred > 0 else a_)
        L.append(f"  cache {f:.0%} ({len(g)} traces; gate picks the hybrid on {int((g.pred > 0).sum())})")
        for k, v in res.items():
            v = np.array(v); b = boot(v)
            L.append(f"    {k:<14} {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {int((v < -1).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "gated_hybrid.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
