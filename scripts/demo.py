"""Demo video: the margin-rule controller replaying two real traces (for the final presentation).

Scene 1, small cache (1% of the unique blocks), meta:block_traces_1: the controller switches away from S3-FIFO.
Scene 2, large cache (10%), cp:w32: following last window's winner loses, the controller stays on S3-FIFO.
The presenter explains it out loud; on screen there are only the curves, the shadow hit rates and the decision.

For each scene three caches replay the first 3M requests (six 500k windows), per request, with the same carry
mechanics as run_plan: always default S3-FIFO; "follow the winner" (switch to last window's best candidate,
margin 0); and the margin rule with the margin and switching cost chosen for that trace's source without it
(margin_switcher_summary_avg). The per-window estimates come from the shadow rates in s3fifo_tuning_raw_avg.

  python -u scripts/demo.py --out results/real --video results/demo/demo.mp4
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, make  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.margin_switcher import plan_for  # noqa: E402

SCENES = [("meta:block_traces_1", "0.01", "Small cache: 1% of the blocks the trace touches", "Meta block storage, trace 1"),
          ("cp:w32", "0.1", "Large cache: 10% of the blocks the trace touches", "CloudPhysics VM disk, trace w32")]
NICE = {DEFAULT: "S3-FIFO (default)", "Cacheus": "CACHEUS", "WTinyLFU": "W-TinyLFU"}
C_OURS, C_NAIVE, C_BASE = "#184f95", "#c2410c", "#8a8984"
INK, MUTED, GRID, BG = "#1f1e1c", "#6b6a66", "#e5e4e0", "#ffffff"
ROLL = 100_000


def nice(c):
    if c in NICE:
        return NICE[c]
    m = re.match(r"S3FIFO\(s=([\d.]+),t=(\d)\)", c)
    return f"S3-FIFO (small {float(m.group(1)):.0%}, t={m.group(2)})" if m else c


def plan_hits(lcs, ids, cap, plan):
    """per-request hits of a plan, carry mechanics identical to s3fifo_tuning.run_plan"""
    R = lcs.Request
    last, prev_counts, cur = {}, {}, plan[0]
    cache = make(lcs, cur, cap)
    out = np.zeros(NWIN * W, dtype=bool)
    for w in range(NWIN):
        if w > 0 and plan[w] != cur:
            new = make(lcs, plan[w], cap)
            resident = [o for o in last if cache.find(R(obj_size=1, obj_id=o), False) is not None]
            resident.sort(key=last.get)
            for o in resident:
                new.insert(R(obj_size=1, obj_id=o))
                if prev_counts.get(o, 0) >= 2:
                    new.get(R(obj_size=1, obj_id=o))
            cache, cur = new, plan[w]
        counts, base = {}, w * W
        for t, o in enumerate(ids[w * W:(w + 1) * W]):
            out[base + t] = bool(cache.get(R(obj_size=1, obj_id=o)))
            last[o] = base + t
            counts[o] = counts.get(o, 0) + 1
        prev_counts = counts
    return out


def scene_data(lcs, o, tmp, trace, fr):
    fn = os.path.join(tmp, f"{trace.replace(':', '_')}_{fr}.npz")
    d = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    txt = open(os.path.join(o, f"margin_switcher_summary_avg_f{fr}.txt")).read()
    src = trace.split(":")[0]
    m = re.search(rf"held-out {src}: cost ([\d.]+) pts, margin ([\d.]+) pts", txt)
    cost, margin = float(m.group(1)), float(m.group(2))
    cont = {c: np.array([d.loc[trace, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS}
    plans = {"ours": plan_for(cont, margin), "naive": plan_for(cont, 0.0), "base": [DEFAULT] * NWIN}
    stored = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace").loc[trace, "plan"]
    assert ">".join(plans["ours"]) == stored, "demo plan differs from the evaluated margin-rule plan"
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True)
        hits = {k: z[k] for k in plans}
    else:
        ids = read_records(paths()[trace], NWIN * W)["id"].tolist()
        cap = int(d.loc[trace, "capacity"])
        hits = {k: plan_hits(lcs, ids, cap, p) for k, p in plans.items()}
        np.savez(fn, **hits)
    return dict(cont=cont, plans=plans, hits=hits, cost=cost, margin=margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--video", default="results/demo/demo.mp4")
    ap.add_argument("--tmp", default="/tmp/demo")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frames-only", action="store_true", help="write a few still frames for checking")
    a = ap.parse_args()
    import libcachesim as lcs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    os.makedirs(a.tmp, exist_ok=True)
    os.makedirs(os.path.dirname(a.video), exist_ok=True)
    data = [scene_data(lcs, a.out, a.tmp, t, fr) for t, fr, _, _ in SCENES]
    for (t, fr, _, _), s in zip(SCENES, data):
        b = 1 - s["hits"]["base"][W:].mean()
        print(t, fr, "plans:", {k: ">".join(nice(x) for x in p) for k, p in s["plans"].items()})
        print("   misses vs default S3-FIFO, windows 2-6: ours %+.2f%%, follow-the-winner %+.2f%%" % (
            ((1 - s["hits"]["ours"][W:].mean()) / b - 1) * 100, ((1 - s["hits"]["naive"][W:].mean()) / b - 1) * 100))

    plt.rcParams.update({"font.size": 14})
    fig = plt.figure(figsize=(16, 9), dpi=120)
    STEP = 12_500
    PAUSE = int(3 * a.fps)
    LINES = [("ours", "ours (margin rule)", "tab:blue", 2.5, "-"), ("naive", "follow last winner", "tab:orange", 2, "-"),
             ("base", "S3-FIFO (default)", "tab:gray", 1.8, "--")]

    def short(c):
        if c == DEFAULT:
            return "S3-FIFO"
        m = re.match(r"S3FIFO\(s=([\d.]+),t=(\d)\)", c)
        return f"S3-FIFO s={float(m.group(1)):.0%},t={m.group(2)}" if m else nice(c)

    def scene_frames():
        for pos in range(STEP, NWIN * W + 1, STEP):
            yield pos
            if pos % W == 0 and pos < NWIN * W:
                for _ in range(PAUSE):
                    yield pos

    def draw_scene(k, pos):
        trace, fr, _, _ = SCENES[k]
        s = data[k]
        fig.clf()
        ax = fig.add_axes([0.06, 0.1, 0.58, 0.78])
        for key, lab, col, lw, ls in LINES:
            h = s["hits"][key].astype(float)
            cs = np.concatenate([[0], np.cumsum(1 - h)])
            idx = np.arange(ROLL, NWIN * W + 1, 2500)
            mr = (cs[idx] - cs[idx - ROLL]) / ROLL * 100
            keep = idx <= pos
            ax.plot(idx[keep] / 1e6, mr[keep], color=col, lw=lw, ls=ls, label=lab)
            if key == "base":
                lo, hi = mr.min(), mr.max()
        for key, lab, col, lw, ls in LINES:
            h = s["hits"][key].astype(float)
            cs = np.concatenate([[0], np.cumsum(1 - h)])
            mr = (cs[idx] - cs[idx - ROLL]) / ROLL * 100
            lo, hi = min(lo, mr.min()), max(hi, mr.max())
        ax.set_ylim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1)
        ax.set_xlim(0, NWIN * W / 1e6)
        for w in range(1, NWIN):
            ax.axvline(w * W / 1e6, color="0.85", lw=1, zorder=0)
        cur_w = min(NWIN - 1, (pos - 1) // W)
        ytop = ax.get_ylim()[1]
        for w in range(cur_w + 1):
            p = s["plans"]["ours"][w]
            lab = short(p)
            ax.text((w + 0.5) * W / 1e6, ytop, lab, ha="center", va="bottom", fontsize=11,
                    color="tab:blue" if p != DEFAULT else "0.4")
        ax.set_xlabel("requests (millions)")
        ax.set_ylabel("miss ratio over last 100k requests (%)")
        ax.set_title(f"{trace}, cache = {float(fr):.0%} of unique blocks", loc="left", pad=28)
        ax.legend(loc="lower left", fontsize=12)

        rp = fig.add_axes([0.765, 0.42, 0.21, 0.42])
        done = pos // W
        if done == 0:
            rp.axis("off")
        else:
            w = min(done, NWIN) - 1
            cur = s["plans"]["ours"][w]
            rates = {c: s["cont"][c][w] * 100 for c in CANDS}
            top = sorted([c for c in CANDS if c != "S3FIFO"], key=lambda c: -rates[c])[:5]
            if cur not in top:
                top = top[:4] + [cur]
            names = [short(c) for c in top][::-1]
            vals = [rates[c] for c in top][::-1]
            rp.barh(names, vals, color=["tab:blue" if c == cur else "lightsteelblue" for c in top][::-1])
            lo2 = min(vals) - 1.5
            rp.set_xlim(lo2, max(vals) + 0.8)
            for i, v in enumerate(vals):
                rp.text(v + 0.05, i, f"{v:.1f}", va="center", fontsize=11)
            rp.set_title(f"shadow hit rates, window {w + 1} (%)", fontsize=13, loc="left")
            rp.tick_params(labelsize=11)
            for sp in ("top", "right"):
                rp.spines[sp].set_visible(False)
            if w + 1 < NWIN:
                best = max(CANDS, key=lambda c: rates[c])
                lead = rates[best] - rates[cur]
                nxt = s["plans"]["ours"][w + 1]
                op = ">" if lead > s["margin"] else "<"
                fig.text(0.71, 0.33, f"lead {lead:.2f} {op} margin {s['margin']:g}", fontsize=14)
                fig.text(0.71, 0.285, ("window %d: " % (w + 2)) + (f"switch to {short(nxt)}" if nxt != cur else "stay"),
                         fontsize=14, color="tab:blue", weight="bold")
        if pos > W:
            b = (1 - s["hits"]["base"][W:pos]).sum()
            d = [((1 - s["hits"][k][W:pos]).sum() / b - 1) * 100 for k in ("ours", "naive")]
            fig.text(0.71, 0.18, "misses vs S3-FIFO (from window 2)", fontsize=12, color="0.35")
            fig.text(0.71, 0.135, f"ours {d[0]:+.1f}%", fontsize=14, color="tab:blue")
            fig.text(0.71, 0.095, f"follow last winner {d[1]:+.1f}%", fontsize=14, color="tab:orange")

    if a.frames_only:
        for k, pos in ((0, 500_000), (0, 2_000_000), (1, 1_500_000), (1, 3_000_000)):
            draw_scene(k, pos)
            fig.savefig(os.path.join(os.path.dirname(a.video), f"frame_{k}_{pos}.png"))
        return
    writer = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20"])
    with writer.saving(fig, a.video, dpi=120):
        for k in range(len(SCENES)):
            for pos in scene_frames():
                draw_scene(k, pos)
                writer.grab_frame()
            for _ in range(int(3 * a.fps)):
                writer.grab_frame()
    print("wrote", a.video)


if __name__ == "__main__":
    main()
