"""Headroom and lead persistence on all traces, both libCacheSim versions (input: native_rates_{lib}.csv).

Per trace and cache size, windows 2..n, hit-rate points over default S3-FIFO(s=0.1,t=2):
  static    best single candidate in hindsight (what tuning the policy once would give at most)
  ceiling   best candidate in every window, switches free (what switching could give at most)
  switch    ceiling minus static: the part only switching can reach
Lead persistence: over all boundaries, the slope of the next-window lead of the candidate that led the last window
on its lead (as break_even.py), per set, cache size and library version, and per trace (pooled over boundaries,
at least 4), which is then related to the per-trace gain of the persistence rule in the confirmation runs.

  python scripts/native_analysis.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

DEFAULT = "S3FIFO(s=0.1,t=2)"
SIZES = (0.01, 0.05, 0.1)


def per_trace(g):
    """g: rows of one trace and size (one per candidate) -> dict of measures"""
    nw = int(g.nwin.iloc[0])
    R = g.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
    d = R.loc[DEFAULT].values
    ws = slice(1, nw)
    static = (R.values[:, ws].mean(axis=1).max() - d[ws].mean()) * 100
    ceiling = (R.values[:, ws].max(axis=0).mean() - d[ws].mean()) * 100
    x, y = [], []
    for w in range(1, nw):
        b = R.iloc[:, w - 1].idxmax()
        if b == DEFAULT:
            continue
        x.append((R.loc[b].iloc[w - 1] - d[w - 1]) * 100)
        y.append((R.loc[b].iloc[w] - d[w]) * 100)
    best_static = R.values[:, ws].mean(axis=1).argmax()
    return {"static": static, "ceiling": ceiling, "switch": ceiling - static, "x": x, "y": y,
            "best_static": R.index[best_static], "arc_miss": 1 - R.loc["ARC"].values[ws].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    L = ["HEADROOM AND LEAD PERSISTENCE ON ALL TRACES (native controller, each candidate alone, windows of 500k, up "
         "to 12M requests). Hit-rate points over default S3-FIFO, mean over traces [95% CI]; persistence = slope of "
         "next-window lead on last-window lead of the leader (1 = leads last in full)."]
    rows = []
    for lib in ("v035", "master"):
        p = os.path.join(o, f"native_rates_{lib}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        # paths() also finds 4 MSR traces that are not among the 38 of the study: keep them apart
        study = set(pd.read_csv(os.path.join(o, "s3fifo_tuning_raw_avg_f0.01.csv")).trace)
        df.loc[(df.set == "study") & ~df.trace.isin(study), "set"] = "msr_extra"
        L.append(f"\nlibCacheSim {lib}")
        for st in ("study", "msr_extra", "cp_extra", "new", "block", "beyond"):
            sub = df[df.set != "beyond"] if st == "block" else df[df.set == st]
            if not len(sub):
                continue
            for f in SIZES:
                gs = sub[np.isclose(sub["size"], f)]
                pts = [dict(per_trace(g), trace=t, set=g.set.iloc[0], source=g.source.iloc[0])
                       for t, g in gs.groupby("trace") if g.cand.nunique() == 17]
                if not pts:
                    continue
                x = np.concatenate([q["x"] for q in pts])
                y = np.concatenate([q["y"] for q in pts])
                slope = np.polyfit(x, y, 1)[0] if len(x) > 2 else np.nan
                big = x >= 2
                s_m = boot(np.array([q["static"] for q in pts]))
                c_m = boot(np.array([q["ceiling"] for q in pts]))
                w_m = boot(np.array([q["switch"] for q in pts]))
                L.append(f"  {st:<8} cache {f:.0%} ({len(pts)} traces): static {s_m[0]:+.2f} [{s_m[1]:+.2f}, "
                         f"{s_m[2]:+.2f}] | ceiling {c_m[0]:+.2f} | switching-only {w_m[0]:+.2f} [{w_m[1]:+.2f}, "
                         f"{w_m[2]:+.2f}] | persistence {slope:+.2f} ({len(x)} boundaries; leads >= 2 pts keep "
                         f"{y[big].mean() / x[big].mean() if big.any() else np.nan:.2f} of their size)")
                if st != "block":
                    for q in pts:
                        xs, ys = np.array(q["x"]), np.array(q["y"])
                        rows.append({"lib": lib, "set": st, "source": q["source"], "trace": q["trace"], "size": f,
                                     "static": q["static"], "ceiling": q["ceiling"], "switch": q["switch"],
                                     "best_static": q["best_static"], "n_bound": len(xs),
                                     "persist_trace": (np.dot(xs, ys) / np.dot(xs, xs)) if len(xs) >= 4 and np.dot(xs, xs) > 0 else np.nan})
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(o, "native_analysis_traces.csv"), index=False)
    # does per-trace persistence predict the persistence rule's gain? (confirmation runs, v0.3.5 and master)
    L.append("\nPer-trace persistence vs the persistence rule's gain on the same trace (Spearman rho, p):")
    for lib, tag in (("v035", "_new"), ("master", "_new_libmaster"), ("v035", "")):
        cp = os.path.join(o, f"confirm_new_traces_raw{tag}.csv")
        if not os.path.exists(cp) or not len(pt):
            continue
        c = pd.read_csv(cp)
        c["trace"] = c.source + ":" + c.trace if tag else "cp:" + c.trace
        for f in SIZES:
            cc = c[np.isclose(c["size"], f)]
            g = []
            for _, r in cc.iterrows():
                ws = range(1, int(r.nwin))
                dm = np.mean([1 - r[f"default_w{w + 1}"] for w in ws])
                g.append((r.trace, (dm - np.mean([1 - r[f"persist_s5_w{w + 1}"] for w in ws])) * 100))
            g = pd.DataFrame(g, columns=["trace", "gain"])
            m = g.merge(pt[(pt.lib == lib) & np.isclose(pt["size"], f)], on="trace").dropna(subset=["persist_trace"])
            if len(m) >= 10:
                r1, p1 = spearmanr(m.persist_trace, m.gain)
                r2, p2 = spearmanr(m.switch, m.gain)
                L.append(f"  {lib} confirm{tag or '_cp_extra'} cache {f:.0%} ({len(m)} traces): gain vs persistence "
                         f"rho {r1:+.2f} (p {p1:.2g}); gain vs switching-only headroom rho {r2:+.2f} (p {p2:.2g})")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "native_analysis.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
