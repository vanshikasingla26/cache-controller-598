"""A persistence bound for online re-tuning, checked against what in-place tuning achieves.

Model. Let L_w be the hindsight per-window lead: the best of the K settings in window w minus the default, in hit-rate
points, and let the lead of window w's winner one window later follow L_{w+1}^{(b_w)} = rho * L_w + noise with zero-mean
noise (rho = lead persistence, the slope used everywhere else in this work). A causal rule sees windows up to w and picks
a setting for window w+1. Under this model the best it can expect from following any information in window w is
rho * E[L_w] per window (it can do no better in expectation than the winner's predicted lead, and following the winner
achieves it), less the cost of each change. For in-place changes the cost is close to zero, so

    expected online gain  <=  rho * G_free,      G_free = mean_w L_w  (free switching with hindsight)

This script measures, per new trace and cache size, from the 15 fixed S3-FIFO settings' per-window hit rates
(s3fifo_static_grid_new_*_lcs.csv): G_free, rho, the bound rho * G_free, follow-the-leader on the fixed settings' rates
(FTL), and the gain in-place tuning actually achieved on the live cache (adaptive_s3fifo_test_raw_wide_lcs.csv).
All in % of ARC's misses, windows 2..n. It reports how well the bound predicts the achieved gain across traces, and how
much of the hindsight gain is lost to imperfect persistence.
Output: results/real/persistence_bound.txt

  python scripts/persistence_bound.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

R = "results/real"
GRID = [(s, t) for s in (0.01, 0.05, 0.1, 0.2, 0.4) for t in (1, 2, 3)]


def main():
    st = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(R, "s3fifo_static_grid_new_*_lcs.csv"))])
    ad = pd.read_csv(os.path.join(R, "adaptive_s3fifo_test_raw_wide_lcs.csv"))
    for d in (st, ad):
        d["size"] = d["size"].round(4)
    m = st.merge(ad[["trace", "size"] + [c for c in ad.columns if c.startswith(("adaptive_w", "ARC_w", "static_w"))]],
                 on=["trace", "size"], suffixes=("", "_ad"))
    rows = []
    for _, r in m.iterrows():
        nw = int(r.nwin)
        H = np.array([[r[f"s{s:g}_t{t}_w{w + 1}"] for w in range(nw)] for s, t in GRID])  # K x W
        d = H[GRID.index((0.1, 2))]
        arc_miss = np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(1, nw)])
        lead = H.max(0) - d                     # L_w
        win = H.argmax(0)
        x = lead[1:nw - 1]                      # lead in window w (w = 2..n-1)
        y = np.array([H[win[w], w + 1] - d[w + 1] for w in range(1, nw - 1)])  # winner's lead one window later
        rho = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        g_free = lead[1:].mean() * 100 / arc_miss
        ftl = np.mean([H[win[w - 1], w] - d[w] for w in range(1, nw)]) * 100 / arc_miss
        achieved = (np.mean([1 - r[f"static_w{w + 1}"] for w in range(1, nw)]) -
                    np.mean([1 - r[f"adaptive_w{w + 1}"] for w in range(1, nw)])) * 100 / arc_miss
        rows.append({"trace": r.trace, "size": r["size"], "rho": rho, "g_free": g_free, "bound": max(rho, 0) * g_free,
                     "ftl": ftl, "achieved": achieved})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "persistence_bound_raw.csv"), index=False)
    L = ["PERSISTENCE BOUND FOR IN-PLACE RE-TUNING, new traces, 15 S3-FIFO settings. % of ARC's misses, windows 2..n.",
         "  G_free: hindsight best setting per window | rho: lead persistence | bound: rho x G_free | FTL: follow the leader on",
         "  the fixed settings' rates | achieved: in-place tuning on the live cache"]
    for f in (0.01, 0.05, 0.1):
        g = df[np.isclose(df["size"], f)]
        L.append(f"  cache {f:.0%} ({len(g)} traces): mean G_free {g.g_free.mean():.2f}, rho median {g.rho.median():.2f}, "
                 f"bound {g.bound.mean():.2f}, FTL {g.ftl.mean():.2f}, achieved {g.achieved.mean():.2f}")
        rs, ps = spearmanr(g.bound, g.achieved)
        rp, pp = pearsonr(g.bound, g.achieved)
        rs2, _ = spearmanr(g.g_free, g.achieved)
        slope = float(np.dot(g.bound, g.achieved) / np.dot(g.bound, g.bound))
        L.append(f"    bound vs achieved per trace: Spearman {rs:+.2f} (p {ps:.1g}), Pearson {rp:+.2f}, slope through 0 "
                 f"{slope:.2f}; G_free alone vs achieved: Spearman {rs2:+.2f}")
        L.append(f"    achieved above the bound on {int((g.achieved > g.bound + 0.05).sum())} traces; "
                 f"share of the hindsight gain lost to imperfect persistence: {1 - g.bound.mean() / g.g_free.mean():.0%}")
    allr = spearmanr(df.bound, df.achieved)
    L.append(f"  all sizes: bound vs achieved Spearman {allr[0]:+.2f} (p {allr[1]:.1g})")
    L += switching_part()
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "persistence_bound.txt"), "w").write(txt + "\n")


def switching_part():
    """The same model for whole-policy switching: 17 candidates (native_rates_master.csv, new set), achieved = the
    persistence rule on the live cache (confirm_new_traces_raw_new_libmaster.csv). Switching costs warm-up, so
    achieved ~ rho x G_free - c x switches; c is fitted per cache size by least squares (% of ARC's misses per switch)."""
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"))
    rates = rates[rates.set == "new"]
    c = pd.read_csv(os.path.join(R, "confirm_new_traces_raw_new_libmaster.csv"))
    c["key"] = c.source + ":" + c.trace
    c["size"] = c["size"].round(4)
    cm = c.set_index(["key", "size"])
    out = ["  WHOLE-POLICY SWITCHING (17 candidates, persistence rule), same model with a cost per switch:"]
    for f in (0.01, 0.05, 0.1):
        xs, sw, ach = [], [], []
        for (t, sz), g in rates[np.isclose(rates["size"], f)].groupby(["trace", "size"]):
            if g.cand.nunique() != 17 or (t, round(sz, 4)) not in cm.index:
                continue
            r = cm.loc[(t, round(sz, 4))]
            nw = int(g.nwin.iloc[0])
            H = g.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
            d = H.loc["S3FIFO(s=0.1,t=2)"].values
            Hv = H.values
            lead = Hv.max(0) - d
            win = Hv.argmax(0)
            x = lead[1:nw - 1]
            y = np.array([Hv[win[w], w + 1] - d[w + 1] for w in range(1, nw - 1)])
            rho = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
            arc = np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(1, nw)])
            xs.append(max(rho, 0) * lead[1:].mean() * 100 / arc)
            ach.append((np.mean([1 - r[f"default_w{w + 1}"] for w in range(1, nw)]) -
                        np.mean([1 - r[f"persist_s5_w{w + 1}"] for w in range(1, nw)])) * 100 / arc)
            sw.append(r.persist_s5_switches)
        xs, sw, ach = map(np.array, (xs, sw, ach))
        A = np.c_[xs, -sw]
        coef, *_ = np.linalg.lstsq(A, ach, rcond=None)
        pred = A @ coef
        rs = spearmanr(xs, ach)[0]
        rp = pearsonr(pred, ach)[0]
        out.append(f"    cache {f:.0%} ({len(xs)} traces): bound {xs.mean():.2f}, achieved {ach.mean():.2f}, switches/trace "
                   f"{sw.mean():.1f}; bound vs achieved Spearman {rs:+.2f}; fit achieved = {coef[0]:.2f} x bound - "
                   f"{coef[1]:.2f} x switches, Pearson {rp:+.2f}")
    return out


if __name__ == "__main__":
    main()
