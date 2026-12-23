"""Predicting, from the start of a trace, whether whole-policy switching will pay on the rest of it.

Inputs per trace and cache size, all from the first K = 6 windows (3M requests):
  early persistence     share of a window's lead kept one window later (scripts/early_persistence.py)
  workload features     native/trace_features: unique ratio, one-hit share, top-1%/10% shares, sequential share,
                        first-access share, overlap with the previous window, reuse-gap histogram, and how much the
                        unique ratio, first-access share and overlap move between windows
Target: the persistence rule's gain over default S3-FIFO on windows 7..n, % of ARC's misses (frozen settings).
Traces: the study and new block traces with switching runs and more than 8 windows.

  A. Leave-one-source-out over all of them (Alibaba, CloudPhysics, Tencent, Meta, MSR): Spearman rho between the
     predicted and the actual gain for (1) early persistence alone, (2) a gradient-boosted model on the features,
     (3) the model on features plus early persistence. One model for all cache sizes, size as a feature.
  B. Train on the study traces, gate on the new ones: allow switching where the predicted gain is above 0.
Output: results/real/persistence_prediction.txt (features cached in results/real/trace_features.csv)

  python scripts/persistence_prediction.py
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.early_persistence import K, early_persist, late_gain  # noqa: E402

R = "results/real"
BIN = os.path.join(os.path.dirname(__file__), "..", "native", "trace_features")
SRC = {"ali": "alibaba", "alibabaBlock": "alibaba", "cp": "cloudphysics", "cloudphysics": "cloudphysics",
       "tencentBlock": "tencent", "meta": "meta", "metaStorage": "meta", "msr": "msr"}


def features(path, cache):
    if path in cache:
        return cache[path]
    out = subprocess.run([BIN, "--trace", path, "--k", str(K)], capture_output=True, text=True, check=True).stdout
    d = {k: float(v) for k, v in (line.split() for line in out.splitlines()) if k != "windows"}
    cache[path] = d
    return d


def build():
    fp = os.path.join(R, "trace_features.csv")
    cache = {r["path"]: {k: v for k, v in r.items() if k != "path"} for r in pd.read_csv(fp).to_dict("records")} \
        if os.path.exists(fp) else {}
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"))
    rows = []
    for setname, cfile in [("study", "confirm_new_traces_raw_libmaster.csv"), ("new", "confirm_new_traces_raw_new_libmaster.csv")]:
        rs = rates[rates.set == setname]
        pe = {(t, round(f, 4)): early_persist(g) for (t, f), g in rs.groupby(["trace", "size"]) if g.cand.nunique() == 17}
        for _, r in pd.read_csv(os.path.join(R, cfile)).iterrows():
            k = (f"{r.source}:{r.trace}", round(r["size"], 4))
            if k not in pe or int(r.nwin) <= K + 2 or not os.path.exists(r.file):
                continue
            rows.append({"set": setname, "source": SRC[r.source], "path": r.file, "size": k[1], "early": pe[k],
                         "gain": late_gain(r), **features(r.file, cache)})
    pd.DataFrame([{"path": p, **v} for p, v in cache.items()]).to_csv(fp, index=False)
    return pd.DataFrame(rows)


def model():
    return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)


def main():
    df = build()
    fcols = [c for c in df.columns if c not in ("set", "source", "path", "gain", "early")]
    L = [f"PREDICTING WHETHER SWITCHING PAYS, from the first {K} windows. {len(df)} trace-size pairs "
         f"({df.path.nunique()} traces). Target: persistence rule's gain on windows {K + 1}..n, % of ARC's misses."]
    pred = {"early persistence": df.early.values.copy(), "features": np.zeros(len(df)), "features + early": np.zeros(len(df))}
    for s in df.source.unique():
        tr, te = df.source != s, df.source == s
        for name, cols in [("features", fcols), ("features + early", fcols + ["early"])]:
            m = model().fit(df.loc[tr, cols], df.loc[tr, "gain"])
            pred[name][te.values] = m.predict(df.loc[te, cols])
    L.append("  A. leave-one-source-out, Spearman rho between predicted and actual gain:")
    for name, p in pred.items():
        parts = []
        for f in (0.01, 0.05, 0.1):
            mk = np.isclose(df["size"], f)
            rho, pv = spearmanr(p[mk], df.gain.values[mk])
            parts.append(f"{f:.0%} {rho:+.2f} (p {pv:.2g})")
        rho, pv = spearmanr(p, df.gain)
        L.append(f"    {name:<18} " + "  ".join(parts) + f"  | all {rho:+.2f}")
    st, nw = df[df.set == "study"], df[df.set == "new"]
    L.append(f"  B. trained on the study traces ({len(st)} pairs), switching allowed on new traces where the predicted gain > 0:")
    for name, cols in [("features", fcols), ("features + early", fcols + ["early"])]:
        m = model().fit(st[cols], st.gain)
        allow = m.predict(nw[cols]) > 0
        for f in (0.01, 0.05, 0.1):
            mk = np.isclose(nw["size"], f)
            g = np.where(allow[mk], nw.gain.values[mk], 0.0)
            a_ = nw.gain.values[mk]
            gm, ga = boot(g), boot(a_)
            L.append(f"    {name:<18} {f:.0%}: allowed on {int(allow[mk].sum())}/{int(mk.sum())} | gated {gm[0]:+.2f} "
                     f"[{gm[1]:+.2f}, {gm[2]:+.2f}] losses>1% {int((g < -1).sum())} | always {ga[0]:+.2f} losses>1% "
                     f"{int((a_ < -1).sum())}")
    imp = model().fit(df[fcols + ["early"]], df.gain).feature_importances_
    top = sorted(zip(fcols + ["early"], imp), key=lambda x: -x[1])[:6]
    L.append("  most used inputs (all data): " + ", ".join(f"{k} {v:.2f}" for k, v in top))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "persistence_prediction.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
