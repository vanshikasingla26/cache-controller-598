"""Figures for the final report that are not made elsewhere.

  fig10_strategies.png  every strategy minus default S3-FIFO at 1%, 5% and 10% caches, with 95% intervals,
                        read from the corrected summaries (s3fifo_tuning, margin_switcher, gate_switcher,
                        switcher_v2, seed_avg) so the figure always matches the result files
  fig11_timeline.png    miss ratio over time on the two demo traces (needs the per-request hits cached by demo.py)

  python scripts/fig_final.py --out results/real --demo-tmp /tmp/demo
"""
import argparse
import os
import re

import numpy as np

SIZES = ("0.01", "0.05", "0.1")


def grab(path, pattern):
    txt = open(path).read()
    m = re.search(pattern + r"\s*:?\s*([-+]\d+\.\d+)%?\s*\[([-+]\d+\.\d+),\s*([-+]\d+\.\d+)\]", txt)
    if m is None:
        raise ValueError(f"{pattern} not found in {path}")
    return tuple(float(x) for x in m.groups())


def gate(path, fr):
    txt = open(path).read()
    block = txt.split(f"cache {float(fr):.0%} (")[1]
    m = re.search(r"gate_same\s+([-+]\d+\.\d+)%?\s*\[([-+]\d+\.\d+),\s*([-+]\d+\.\d+)\]", block)
    return tuple(float(x) for x in m.groups())


def sampled(o, fr, rule, rs=""):
    txt = open(os.path.join(o, f"sampled_rules_summary{rs}_f{fr}.txt")).read()
    m = re.search(rule + r"\s+sampled\s+([-+]\d+\.\d+)%\s*\[([-+]\d+\.\d+),\s*([-+]\d+\.\d+)\]", txt)
    return tuple(float(x) for x in m.groups())


def collect(o):
    rows = {}
    for fr in SIZES:
        sfx = "" if fr == "0.1" else f"_f{fr}"
        t = os.path.join(o, f"s3fifo_tuning_summary_avg_f{fr}.txt")
        v2 = os.path.join(o, f"switcher_v2_summary{sfx}_avg.txt")
        rows[fr] = {
            "re-tune S3-FIFO": grab(t, "S3FIFO_retuned minus S3FIFO_default"),
            "follow the winner": grab(t, "hybrid minus S3FIFO_default"),
            "margin rule": grab(os.path.join(o, f"margin_switcher_summary_avg_f{fr}.txt"), "margin minus S3FIFO_default"),
            "switch-or-stay classifier": gate(os.path.join(o, "gate_switcher_summary_avg.txt"), fr),
            "learned switcher": grab(v2, r"exact_h1 .*?minus default"),
            "re-tune S3-FIFO ": sampled(o, fr, "retune"),
            "follow the winner ": sampled(o, fr, "follow"),
            "margin rule ": sampled(o, fr, "margin"),
            "learned switcher ": grab(v2, r"mini1_h1 .*?minus default"),
            "re-tune S3-FIFO  ": sampled(o, fr, "retune", "_r0.05"),
            "follow the winner  ": sampled(o, fr, "follow", "_r0.05"),
            "margin rule  ": sampled(o, fr, "margin", "_r0.05"),
            "best per window, no cost": grab(os.path.join(o, f"seed_avg_summary_f{fr}.txt"), r"averaged"),
        }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--demo-tmp", default="/tmp/demo")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    figdir = os.path.join(a.out, "figures")

    rows = collect(a.out)
    names = list(rows["0.01"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.0), sharey=True)
    for ax, fr in zip(axes, SIZES):
        y = np.arange(len(names))[::-1]
        for yi, n in zip(y, names):
            m, lo, hi = rows[fr][n]
            ceil = n.startswith("best per window")
            col = "#bdbcb8" if ceil else ("#0b2f5e" if n.endswith("  ") else "#3f7fd0" if n.endswith(" ") else "#a9cbf2")
            ax.barh(yi, m, color=col, hatch="///" if ceil else None, edgecolor="white", height=0.7)
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="#52514e", elinewidth=0.9, capsize=1.8)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.axhline(len(names) - 5.5, color="#bdbcb8", lw=0.6, ls=":")
        ax.axhline(len(names) - 9.5, color="#bdbcb8", lw=0.6, ls=":")
        ax.axhline(len(names) - 12.5, color="#bdbcb8", lw=0.6, ls=":")
        ax.set_title(f"{float(fr):.0%} cache", fontsize=9, loc="left")
        ax.grid(axis="x", color="#e5e4e0", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("vs default S3-FIFO (%)")
    axes[0].set_yticks(np.arange(len(names))[::-1], [n.strip() for n in names])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#a9cbf2", label="exact hit rates"),
                        Patch(color="#3f7fd0", label="1% sampled shadows"),
                        Patch(color="#0b2f5e", label="5% sampled shadows"),
                        Patch(facecolor="#bdbcb8", hatch="///", edgecolor="white", label="hindsight ceiling")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.55, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(figdir, "fig10_strategies.png"), dpi=220)
    plt.close(fig)

    scenes = [("meta_block_traces_1_0.01.npz", "meta:block_traces_1, 1% cache"), ("cp_w32_0.1.npz", "cp:w32, 10% cache")]
    if all(os.path.exists(os.path.join(a.demo_tmp, f)) for f, _ in scenes):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
        W, ROLL = 500_000, 100_000
        for ax, (f, title) in zip(axes, scenes):
            z = np.load(os.path.join(a.demo_tmp, f))
            for key, lab, col, ls, lw in (("ours", "margin rule", "#184f95", "-", 1.6),
                                          ("naive", "follow last winner", "#c2410c", "-", 1.1),
                                          ("base", "default S3-FIFO", "#52514e", (0, (3, 2)), 1.1)):
                cs = np.concatenate([[0], np.cumsum(1 - z[key].astype(float))])
                idx = np.arange(ROLL, len(cs), 5000)
                ax.plot(idx / 1e6, (cs[idx] - cs[idx - ROLL]) / ROLL * 100, color=col, ls=ls, lw=lw, label=lab)
            for w in range(1, 6):
                ax.axvline(w * W / 1e6, color="#e5e4e0", lw=0.8, zorder=0)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel("requests (millions)")
        axes[0].set_ylabel("miss ratio, last 100k (%)")
        axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fig11_timeline.png"), dpi=220)
    for fr in SIZES:
        print(fr, {k: v[0] for k, v in rows[fr].items()})


if __name__ == "__main__":
    main()
