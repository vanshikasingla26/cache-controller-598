"""Figure for the final report: gains over default S3-FIFO by cache size and one-hit share (final-report feedback).

Traces are split into thirds by their one-hit share (workload_characteristics.csv). For each cache size and third:
  room      per-window ceiling (best of 17 candidates per window, no switching cost)
  realized  margin rule (reactive switcher with a leave-one-source-out margin, margin_switcher_raw)
both as relative miss-ratio reduction vs ARC minus default S3-FIFO, windows 2-6, mean and 95% bootstrap CI.

  python scripts/fig_onehit.py --out results/real --fig results/real/figures/fig8_onehit_by_size.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import POL, boot  # noqa: E402
from scripts.s3fifo_tuning import SETTINGS  # noqa: E402
from scripts.cost_aware_switcher import DEFAULT  # noqa: E402

CANDS = list(SETTINGS) + POL
WIN = range(2, 7)
THIRDS = ["reuse-heavy third", "middle third", "scan-like third"]
COLORS = ["#184f95", "#3987e5", "#86b6ef"]  # sequential blue, darker = more reuse


def rel(v, base, arc):
    m_arc = np.mean(1 - arc)
    return (np.mean(1 - base) - np.mean(1 - v)) / m_arc * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--fig", default="results/real/figures/fig8_onehit_by_size.png")
    ap.add_argument("--rates", default="_avg", help="'_avg': randomized policies averaged over 5 continuous runs "
                    "(fix_random_rates.py); '': original prefix-differenced rates")
    a = ap.parse_args()
    wc = pd.read_csv(os.path.join(a.out, "workload_characteristics.csv")).set_index("trace")
    rows = []
    for fr in ("0.01", "0.05", "0.1"):
        tun = pd.read_csv(os.path.join(a.out, f"s3fifo_tuning_raw{a.rates}_f{fr}.csv")).set_index("trace")
        mg = pd.read_csv(os.path.join(a.out, f"margin_switcher_raw{a.rates}_f{fr}.csv")).set_index("trace")
        for t, r in tun.iterrows():
            g = lambda p: np.array([r[f"{p}_w{w}"] for w in WIN], float)  # noqa: E731
            base, arc = g(f"cont_{DEFAULT}"), g("cont_ARC")
            ceil = np.max([g(f"cont_{c}") for c in CANDS], axis=0)
            marg = np.array([mg.loc[t, f"margin_w{w}"] for w in WIN], float)
            rows.append({"fraction": float(fr), "trace": t, "one_hit": wc.loc[t, "one_hit"],
                         "room": rel(ceil, base, arc), "realized": rel(marg, base, arc)})
    d = pd.DataFrame(rows)
    q = d.drop_duplicates("trace").sort_values("one_hit")
    third = {t: THIRDS[min(2, i * 3 // len(q))] for i, t in enumerate(q.trace)}
    d["third"] = d.trace.map(third)

    L = ["GAINS OVER DEFAULT S3-FIFO BY CACHE SIZE AND ONE-HIT SHARE (relative miss-ratio reduction vs ARC minus "
         "default, windows 2-6, mean [95% CI over traces])"]
    for th in THIRDS:
        oh = d[d.third == th].drop_duplicates("trace").one_hit
        L.append(f"  {th}: {len(oh)} traces, one-hit share {oh.min():.2f} to {oh.max():.2f}")
    stats = {}
    for fr in (0.01, 0.05, 0.1):
        for th in THIRDS:
            g = d[(d.fraction == fr) & (d.third == th)]
            for k in ("room", "realized"):
                stats[(fr, th, k)] = boot(g[k].values)
            (rm, rl, rh), (zm, zl, zh) = stats[(fr, th, "room")], stats[(fr, th, "realized")]
            L.append(f"  cache {fr:.0%}, {th:<18} room {rm:+.2f} [{rl:+.2f}, {rh:+.2f}]   "
                     f"margin rule {zm:+.2f} [{zl:+.2f}, {zh:+.2f}]")
    d.to_csv(os.path.join(a.out, f"onehit_by_size{a.rates}.csv"), index=False)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, f"onehit_by_size_summary{a.rates}.txt"), "w") as fh:
        fh.write(txt + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    x = np.arange(3)
    wbar = 0.26
    for ax, k, title in ((axes[0], "room", "Room: best candidate per window, no cost"),
                         (axes[1], "realized", "Realized: margin rule, held-out source")):
        for j, th in enumerate(THIRDS):
            m = [stats[(fr, th, k)] for fr in (0.01, 0.05, 0.1)]
            ys = np.array([s[0] for s in m])
            err = np.array([[s[0] - s[1] for s in m], [s[2] - s[0] for s in m]])
            ax.bar(x + (j - 1) * (wbar + 0.02), ys, wbar, color=COLORS[j], edgecolor="white", linewidth=1,
                   label=th.replace(" third", ""))
            ax.errorbar(x + (j - 1) * (wbar + 0.02), ys, yerr=err, fmt="none", ecolor="#52514e", elinewidth=1, capsize=2)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(x, ["1% cache", "5% cache", "10% cache"])
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% fewer misses than\ndefault S3-FIFO (ARC-relative)")
    axes[1].legend(title="traces by one-hit share", frameon=False, fontsize=8, title_fontsize=8, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=200)


if __name__ == "__main__":
    main()
