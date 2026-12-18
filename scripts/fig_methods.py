"""fig14_methods.png: the methods on the 92 new traces, by cache size, read from the result files.

Bars: mean gain over default S3-FIFO in % of ARC's misses with 95% bootstrap intervals, for ARC (best-known
adaptive policy in the candidate set), switching whole policies (persistence rule, 5% shadows), in-place tuning of
S3-FIFO (wide grid, 5% shadows), and the best fixed S3-FIFO setting per trace in hindsight (not reachable, gray).

  python scripts/fig_methods.py --out results/real
"""
import argparse
import os
import re

import numpy as np

COL = {"ARC": "#9c9c9c", "switching whole policies": "#257de0", "in-place S3-FIFO tuning": "#f47230",
       "best fixed setting (hindsight)": "#d9d8d4"}


def grab(path, label_re):
    out = {}
    size = None
    for line in open(path):
        if line.lstrip().startswith("same "):   # the learned-policy subset block follows; not the full set
            break
        m = re.match(r"\s+cache (\d+)%", line)
        if m:
            size = m.group(1)
        m = re.match(label_re, line)
        if m and size:
            out[size] = tuple(float(x) for x in m.groups())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    num = r"([+-][\d.]+)%? \[([+-][\d.]+), ([+-][\d.]+)\]"
    d = {
        "ARC": grab(os.path.join(a.out, "literature_baselines.txt"), r"\s+ARC\s+" + num),
        "switching whole policies": grab(os.path.join(a.out, "literature_baselines.txt"), r"\s+persist_s5\s+" + num),
        "in-place S3-FIFO tuning": grab(os.path.join(a.out, "s3fifo_static_grid.txt"), r"\s+adaptive \(in place\)\s+" + num),
        "best fixed setting (hindsight)": grab(os.path.join(a.out, "s3fifo_static_grid.txt"), r"\s+best fixed \(hindsight\)\s+" + num),
    }
    sizes = ["1", "5", "10"]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    w = 0.2
    for i, (k, v) in enumerate(d.items()):
        x = np.arange(3) + (i - 1.5) * w
        m = np.array([v[s][0] for s in sizes])
        lo = np.array([v[s][1] for s in sizes])
        hi = np.array([v[s][2] for s in sizes])
        ax.bar(x, m, w * 0.9, color=COL[k], label=k, edgecolor="white", linewidth=0.5)
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor="#2b2b2b", lw=0.7, capsize=1.5)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(range(3), [f"{s}% cache" for s in sizes])
    ax.set_ylabel("gain over S3-FIFO\n(% of ARC's misses)")
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    fig.savefig(os.path.join(a.out, "figures", "fig14_methods.png"), dpi=250)


if __name__ == "__main__":
    main()
