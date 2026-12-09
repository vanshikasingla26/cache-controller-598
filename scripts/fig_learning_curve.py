"""Figure for the learning curve (learning_curve.py): held-out CloudPhysics gain of the learned switcher vs the
number of extra CloudPhysics training traces, one panel per cache size, with the margin rule as a reference.

  python scripts/fig_learning_curve.py --out results/real --fig results/real/figures/fig9_learning_curve.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

KS = (0, 10, 20, 30, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--fig", default="results/real/figures/fig9_learning_curve.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, fr in zip(axes, ("0.01", "0.05", "0.1")):
        r = pd.read_csv(os.path.join(a.out, f"learning_curve_raw_f{fr}.csv"))
        s = np.array([boot(r[r.k == k].groupby("trace").gain_rel.mean().values) for k in KS])
        ax.fill_between(KS, s[:, 1], s[:, 2], color="#86b6ef", alpha=0.45, lw=0)
        ax.plot(KS, s[:, 0], color="#184f95", lw=2, marker="o", ms=4, label="learned switcher")
        txt = open(os.path.join(a.out, f"learning_curve_summary_f{fr}.txt")).read()
        ref = float(txt.split("no extra data): ")[1].split("%")[0])
        ax.axhline(ref, color="#52514e", lw=1, ls="--", label="margin rule (no extra data)")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(KS)
        ax.set_xlabel("extra CloudPhysics training traces")
        ax.set_title(f"{float(fr):.0%} cache", fontsize=9, loc="left")
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% fewer misses than\ndefault S3-FIFO (ARC-relative)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=200)


if __name__ == "__main__":
    main()
