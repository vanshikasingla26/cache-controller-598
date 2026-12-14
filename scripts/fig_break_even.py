"""fig12_break_even.png: does a lead seen in one window still hold in the next?

For the 21 traces with 12M requests (24 windows), boundaries are binned by the lead the best candidate had over
default S3-FIFO in the window just finished; each line is the mean lead the same candidate has in the next window,
per cache size (from break_even.csv). The dashed line is a lead that persists in full. Read from the result file,
so the figure always matches it.

  python scripts/fig_break_even.py --out results/real
"""
import argparse
import os

import pandas as pd

COLORS = {"0.01": "#257de0", "0.05": "#f47230", "0.1": "#00b894"}
MARKERS = {"0.01": "o", "0.05": "s", "0.1": "^"}
MID = {0.0: 0.25, 0.5: 0.75, 1.0: 1.5, 2.0: 3, 4.0: 6, 8.0: 12}   # left edge of the bin -> plotted x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--data", default="12M, 24 windows")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    d = pd.read_csv(os.path.join(a.out, "break_even.csv"), dtype={"size": str})
    d = d[d.data == a.data]
    d["size"] = d["size"].map(lambda s: f"{float(s):g}")
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot([0.2, 13], [0.2, 13], ls="--", color="#9c9c9c", lw=1)
    ax.text(9.5, 11.2, "lead persists", color="#52514e", fontsize=7.5, ha="right")
    for s, g in d.groupby("size"):
        g = g.assign(x=g["bin"].map(lambda b: MID[float(b.strip("[(").split(",")[0])])).sort_values("x")
        lab = f"{float(s):.0%} cache"
        ax.plot(g.x, g.next1, color=COLORS[s], lw=1.6, marker=MARKERS[s], ms=4.5, label=lab)
        ax.annotate(lab, (g.x.iloc[-1], g.next1.iloc[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color="#2b2b2b")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(list(MID.values()))
    ax.set_xticklabels(["<0.5", "0.5-1", "1-2", "2-4", "4-8", ">8"])
    ax.set_xlim(0.2, 22)
    ax.set_xlabel("lead seen in the last window (hit-rate points)")
    ax.set_ylabel("lead in the next window (points)")
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, "fig12_break_even.png"), dpi=220)


if __name__ == "__main__":
    main()
