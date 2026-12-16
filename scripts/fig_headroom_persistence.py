"""fig13_headroom_persistence.png: where switching could help most, leads last least; persistence predicts the gain.

Left: per cache size, over all 174 traces (fixed libCacheSim), the switching-only headroom (ceiling minus best static
policy, hit-rate points) and the lead persistence (share of a lead that is still there one window later) as two
panels with their own axes. Right: per trace on the 92 new traces at a 5% cache, lead persistence against the
persistence rule's gain (5% shadows, frozen settings). Everything is read from result files.

  python scripts/fig_headroom_persistence.py --out results/real
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

C1, C2, INK, MUTED, GRID = "#257de0", "#f47230", "#2b2b2b", "#52514e", "#e5e4e0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    txt = open(os.path.join(a.out, "native_analysis.txt")).read().split("libCacheSim master")[1]
    sizes, head, lo, hi, pers = [], [], [], [], []
    for m in re.finditer(r"block\s+cache (\d+)% \(\d+ traces\).*?switching-only ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]"
                         r" \| persistence ([+-][\d.]+)", txt):
        sizes.append(f"{m.group(1)}%")
        head.append(float(m.group(2))); lo.append(float(m.group(3))); hi.append(float(m.group(4)))
        pers.append(float(m.group(5)))
    fig = plt.figure(figsize=(7.0, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.55)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    x = np.arange(len(sizes))
    ax1.bar(x, head, width=0.55, color=C1)
    ax1.errorbar(x, head, yerr=[np.array(head) - lo, np.array(hi) - head], fmt="none", ecolor=INK, lw=0.8, capsize=2)
    ax1.set_xticks(x, sizes); ax1.set_xlabel("cache size"); ax1.set_title("switching-only headroom\n(hit-rate points)", fontsize=8.5)
    ax2.plot(x, pers, color=C2, marker="o", lw=1.6, ms=4.5)
    ax2.set_xticks(x, sizes); ax2.set_ylim(0, 1); ax2.set_xlabel("cache size")
    ax2.set_title("lead persistence\n(share kept next window)", fontsize=8.5)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    pt = pd.read_csv(os.path.join(a.out, "native_analysis_traces.csv"))
    pt = pt[(pt.lib == "master") & (pt.set == "new") & np.isclose(pt["size"], 0.05)]
    c = pd.read_csv(os.path.join(a.out, "confirm_new_traces_raw_new_libmaster.csv"))
    c = c[np.isclose(c["size"], 0.05)].copy()
    c["trace"] = c.source + ":" + c.trace
    c["gain"] = [(np.mean([1 - r[f"default_w{w + 1}"] for w in range(1, int(r.nwin))])
                  - np.mean([1 - r[f"persist_s5_w{w + 1}"] for w in range(1, int(r.nwin))])) * 100 for _, r in c.iterrows()]
    m = c[["trace", "gain"]].merge(pt, on="trace").dropna(subset=["persist_trace"])
    ax3.axhline(0, color=MUTED, lw=0.8)
    ax3.scatter(m.persist_trace.clip(-1, 1.5), m.gain, s=14, color=C1, edgecolor="white", linewidth=0.6)
    ax3.set_xlabel("lead persistence on the trace")
    ax3.set_ylabel("rule gain (hit-rate points)")
    ax3.set_title("92 new traces, 5% cache", fontsize=8.5)
    ax3.grid(color=GRID, lw=0.6); ax3.set_axisbelow(True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.82)
    d = os.path.join(a.out, "figures")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "fig13_headroom_persistence.png"), dpi=220)


if __name__ == "__main__":
    main()
