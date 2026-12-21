"""Can a controller tell early in a trace whether switching whole policies will pay?

Lead persistence (the share of a window's lead that is still there one window later) predicts the persistence rule's
gain per trace. Here it is measured only on the first K windows (K = 6, the first 3M requests), from the per-window
rates of the 17 candidates, and used to predict the rule's gain on the rest of the trace (windows K+1..n).
A gate then allows family switching only on traces whose early persistence is above a threshold. The threshold is
picked on the 38 study traces (best mean gated gain, per cache size) and applied unchanged to the 92 new traces.
Gains: persistence rule over default S3-FIFO on windows K+1..n, % of ARC's misses over the same windows.
Output: results/real/early_persistence.txt

  python scripts/early_persistence.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

R = "results/real"
DEFAULT = "S3FIFO(s=0.1,t=2)"
K = 6


def early_persist(g):
    nw = int(g.nwin.iloc[0])
    Rt = g.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
    d = Rt.loc[DEFAULT].values
    x, y = [], []
    for w in range(1, min(K, nw)):
        b = Rt.iloc[:, w - 1].idxmax()
        if b == DEFAULT:
            continue
        x.append((Rt.loc[b].iloc[w - 1] - d[w - 1]) * 100)
        y.append((Rt.loc[b].iloc[w] - d[w]) * 100)
    x, y = np.array(x), np.array(y)
    if len(x) == 0 or np.dot(x, x) == 0:
        return 0.0  # no candidate ever led: nothing to switch to
    return float(np.dot(x, y) / np.dot(x, x))


def late_gain(r):
    ws = range(K, int(r.nwin))
    miss = lambda k: np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
    return (miss("default") - miss("persist_s5")) / miss("ARC") * 100


def table(setname, cfile):
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"))
    rates = rates[rates.set == setname]
    pe = {(t, round(f, 4)): early_persist(g) for (t, f), g in rates.groupby(["trace", "size"]) if g.cand.nunique() == 17}
    c = pd.read_csv(os.path.join(R, cfile))
    rows = []
    for _, r in c.iterrows():
        k = (f"{r.source}:{r.trace}", round(r["size"], 4))
        if k in pe and int(r.nwin) > K + 2:
            rows.append({"trace": k[0], "size": k[1], "early": pe[k], "gain": late_gain(r)})
    return pd.DataFrame(rows)


def main():
    st = table("study", "confirm_new_traces_raw_libmaster.csv")
    nw = table("new", "confirm_new_traces_raw_new_libmaster.csv")
    L = [f"EARLY PERSISTENCE (first {K} windows) AS A GATE FOR WHOLE-POLICY SWITCHING. Persistence rule's gain over default "
         f"S3-FIFO on windows {K + 1}..n, % of ARC's misses. Threshold picked on the study traces, applied to the new ones."]
    for f in (0.01, 0.05, 0.1):
        s, n = st[np.isclose(st["size"], f)], nw[np.isclose(nw["size"], f)]
        cands = np.unique(np.r_[-np.inf, s.early.values])
        best = max(cands, key=lambda t: np.where(s.early > t, s.gain, 0).mean())
        rho, p = spearmanr(n.early, n.gain)
        always = n.gain.values
        gated = np.where(n.early > best, n.gain, 0.0)
        a_m, g_m = boot(always), boot(gated)
        L.append(f"  cache {f:.0%}: study {len(s)} traces, new {len(n)} traces; early persistence vs later gain on new: "
                 f"rho {rho:+.2f} (p {p:.2g})")
        L.append(f"    threshold {best:+.2f} (switching allowed on {int((n.early > best).sum())} of {len(n)} new traces)")
        L.append(f"    always switch {a_m[0]:+.2f}% [{a_m[1]:+.2f}, {a_m[2]:+.2f}] | losses > 1%: {int((always < -1).sum())}")
        L.append(f"    gated         {g_m[0]:+.2f}% [{g_m[1]:+.2f}, {g_m[2]:+.2f}] | losses > 1%: {int((gated < -1).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "early_persistence.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
