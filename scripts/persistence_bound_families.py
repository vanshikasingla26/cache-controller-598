"""The persistence bound of scripts/persistence_bound.py, checked on two more tuned families: 2Q (18 settings of Kin x Kout)
and W-TinyLFU (9 window sizes). For each new trace and cache size it takes every fixed setting's per-window hit rates
(static_all_{2q,wt}_raw_*.csv, from scripts/static_all_eval.py), computes G_free (hindsight best setting per window minus
the family's default), rho (lead persistence) and the bound rho x G_free, and compares the bound with what in-place tuning
of that family achieved on the live cache (twoq_raw_*.csv, wtinylfu_raw_*.csv: shadows vs fixed). All in % of ARC's
misses, windows 2..n. Output: results/real/persistence_bound_families.txt

  python scripts/persistence_bound_families.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

R = "results/real"
FAM = {"2q": ("2Q", "twoq_raw_*.csv", "hr_0.25,0.5"), "wt": ("W-TinyLFU", "wtinylfu_raw_*.csv", "hr_0.01")}


def load(pat):
    fs = [f for f in glob.glob(os.path.join(R, pat))]
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["trace", "size"])
    d["size"] = d["size"].round(4)
    return d


def family(key):
    name, livepat, dflt = FAM[key]
    st, live = load(f"static_all_{key}_raw_*.csv"), load(livepat)
    arc = load("adaptive_s3fifo_test_raw_wide_lcs.csv")
    if st is None or live is None:
        return [f"  {name}: no data"], None
    m = st.merge(live, on=["trace", "size"], suffixes=("", "_l")).merge(
        arc[["trace", "size"] + [c for c in arc.columns if c.startswith("ARC_w")]], on=["trace", "size"])
    sets = sorted({re.sub(r"_w\d+$", "", c) for c in st.columns if c.startswith("hr_")})
    rows = []
    for _, r in m.iterrows():
        nw = int(r.nwin)
        H = np.array([[r[f"{s}_w{w + 1}"] for w in range(nw)] for s in sets])
        d = H[sets.index(dflt)]
        arcm = np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(1, nw)])
        lead = H.max(0) - d
        win = H.argmax(0)
        x = lead[1:nw - 1]
        y = np.array([H[win[w], w + 1] - d[w + 1] for w in range(1, nw - 1)])
        rho = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        g = lead[1:].mean() * 100 / arcm
        ftl = np.mean([H[win[w - 1], w] - d[w] for w in range(1, nw)]) * 100 / arcm
        hind_static = (H[:, 1:].mean(1).max() - d[1:].mean()) * 100 / arcm   # best single setting in hindsight
        fixed_chk = np.abs(np.array([r[f"fixed_w{w + 1}"] for w in range(nw)]) - d).max()
        ach = np.mean([r[f"shadows_w{w + 1}"] - r[f"fixed_w{w + 1}"] for w in range(1, nw)]) * 100 / arcm
        rows.append({"trace": r.trace, "size": r["size"], "rho": rho, "g_free": g, "bound": max(rho, 0) * g, "ftl": ftl,
                     "best_static": hind_static, "achieved": ach, "fixed_mismatch": fixed_chk})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, f"persistence_bound_{key}_raw.csv"), index=False)
    L = [f"  {name} ({len(sets)} settings, default {dflt[3:]}); max |fixed from this pass - fixed in the live run| = "
         f"{df.fixed_mismatch.max():.2g}"]
    for f in (0.01, 0.05, 0.1):
        g = df[np.isclose(df["size"], f)]
        if len(g) < 5:
            continue
        rp = pearsonr(g.bound, g.achieved)[0]
        rs = spearmanr(g.bound, g.achieved)[0]
        slope = float(np.dot(g.bound, g.achieved) / np.dot(g.bound, g.bound))
        _, lo, hi = boot(g.achieved.values - g.bound.values)
        L.append(f"    cache {f:.0%} ({len(g)} traces): G_free {g.g_free.mean():.2f}, best single setting {g.best_static.mean():.2f}, "
                 f"rho median {g.rho.median():.2f}, bound {g.bound.mean():.2f}, FTL {g.ftl.mean():.2f}, achieved {g.achieved.mean():.2f}")
        L.append(f"      bound vs achieved: Pearson {rp:+.2f}, Spearman {rs:+.2f}, slope through 0 {slope:.2f}; achieved - bound "
                 f"mean {(g.achieved - g.bound).mean():+.2f} [{lo:+.2f}, {hi:+.2f}]; achieved / bound {g.achieved.mean() / g.bound.mean():.0%}; "
                 f"lost to imperfect persistence {1 - g.bound.mean() / g.g_free.mean():.0%}")
    return L, df


def main():
    L = ["PERSISTENCE BOUND ON 2Q AND W-TINYLFU TUNING, new traces. % of ARC's misses, windows 2..n.",
         "  G_free: hindsight best setting per window | best single setting: one fixed setting picked in hindsight |",
         "  bound: rho x G_free | FTL: follow the leader on fixed rates | achieved: in-place tuning on the live cache"]
    for k in FAM:
        L += family(k)[0]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "persistence_bound_families.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
