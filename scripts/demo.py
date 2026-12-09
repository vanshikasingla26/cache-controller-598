"""Demo video: the margin-rule controller replaying two real traces (for the final presentation).

Scene 1, small cache (1% of the unique blocks), meta:block_traces_1: the controller switches away from S3-FIFO.
Scene 2, large cache (10%), cp:w32: following last window's winner loses, the controller stays on S3-FIFO.
A last card gives the averages over all 38 traces, so the two scenes are read as examples, not as typical.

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

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)

    def card(lines, sub=None):
        fig.clf()
        y = 0.62
        for i, (txt, size, col) in enumerate(lines):
            fig.text(0.5, y, txt, ha="center", va="center", fontsize=size, color=col, weight="bold" if i == 0 else "normal")
            y -= 0.075 if i == 0 else 0.06
        if sub:
            fig.text(0.5, 0.12, sub, ha="center", fontsize=13, color=MUTED)

    STEP = 12_500
    PAUSE = int(2.2 * a.fps)

    def scene_frames(k):
        """yield (request position, show_decision_for_window or None)"""
        for pos in range(STEP, NWIN * W + 1, STEP):
            yield pos, None
            if pos % W == 0 and pos < NWIN * W:
                for _ in range(PAUSE):
                    yield pos, pos // W

    def draw_scene(k, pos, decide):
        trace, fr, title, sub = SCENES[k]
        s = data[k]
        fig.clf()
        fig.text(0.04, 0.94, title, fontsize=24, weight="bold", color=INK)
        fig.text(0.04, 0.895, f"{sub}   ·   replaying the first 3M real requests in six 500k-request windows",
                 fontsize=14, color=MUTED)
        ax = fig.add_axes([0.06, 0.22, 0.56, 0.6])
        x = np.arange(1, NWIN * W + 1)
        series = [("naive", "Follow last window's winner", C_NAIVE, 2.2), ("ours", "Our controller (margin rule)", C_OURS, 3.2),
                  ("base", "Always S3-FIFO (default)", C_BASE, 1.8)]
        ymin, ymax = 1.0, 0.0
        for key, lab, col, lw in series:
            h = s["hits"][key].astype(float)
            cs = np.concatenate([[0], np.cumsum(1 - h)])
            idx = np.arange(ROLL, NWIN * W + 1, 2500)
            mr = (cs[idx] - cs[idx - ROLL]) / ROLL
            ymin, ymax = min(ymin, mr.min()), max(ymax, mr.max())
            keep = idx <= pos
            ax.plot(idx[keep] / 1e6, mr[keep] * 100, color=col, lw=lw, label=lab, solid_capstyle="round",
                    ls=(0, (4, 3)) if key == "base" else "-")
        pad = (ymax - ymin) * 0.15 + 0.005
        ax.set_ylim((ymin - pad) * 100, (ymax + pad) * 100)
        ax.set_xlim(0, NWIN * W / 1e6)
        for w in range(1, NWIN):
            ax.axvline(w * W / 1e6, color=GRID, lw=1.2, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("requests replayed (millions)")
        ax.set_ylabel("miss ratio, last 100k requests (%)")
        ax.axvline(pos / 1e6, color=MUTED, lw=1, ls=":")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=13)
        # policy strip for our controller
        strip = fig.add_axes([0.06, 0.835, 0.56, 0.035])
        strip.set_xlim(0, NWIN)
        strip.axis("off")
        cur_w = min(NWIN - 1, (pos - 1) // W)
        for w in range(cur_w + 1):
            p = s["plans"]["ours"][w]
            changed = w > 0 and p != s["plans"]["ours"][w - 1]
            strip.add_patch(plt.Rectangle((w + 0.02, 0), 0.96, 1, color=C_OURS if p != DEFAULT else "#c9d9ef", lw=0))
            strip.text(w + 0.5, 0.5, ("switch → " if changed else "") + nice(p).replace(" (default)", ""),
                       ha="center", va="center", fontsize=10.5, color="white" if p != DEFAULT else INK)
        # right panel: what the shadows saw in the last finished window
        rp = fig.add_axes([0.68, 0.22, 0.29, 0.6])
        rp.axis("off")
        done_w = pos // W  # windows fully replayed
        rp.text(0, 1.0, "Shadow caches, last window", fontsize=17, weight="bold", color=INK, va="top")
        if done_w == 0:
            rp.text(0, 0.9, "Window 1 runs on default S3-FIFO\nwhile the shadows collect\nhit rates for 17 candidates.",
                    fontsize=14, color=MUTED, va="top", linespacing=1.5)
        else:
            w = min(done_w, NWIN) - 1
            cur = s["plans"]["ours"][w]
            rates = {c: s["cont"][c][w] * 100 for c in CANDS}
            top = sorted([c for c in CANDS if c != "S3FIFO"], key=lambda c: -rates[c])[:5]  # S3FIFO = default config
            if cur not in top:
                top = top[:4] + [cur]
            lo = min(rates[c] for c in top) - 1.0
            for i, c in enumerate(top):
                y = 0.86 - i * 0.098
                frac = (rates[c] - lo) / (max(rates.values()) - lo)
                rp.add_patch(plt.Rectangle((0, y - 0.045), 0.62 * frac, 0.035, color=C_OURS if c == cur else "#86b6ef", lw=0))
                rp.text(0.64, y - 0.028, f"{rates[c]:.1f}%", fontsize=13, color=INK, va="center")
                rp.text(0.0, y - 0.002, nice(c) + ("   (current)" if c == cur else ""), fontsize=11.5, color=MUTED, va="bottom")
            rp.text(0, 0.86 - 5 * 0.098 + 0.03, "hit rate in window %d" % (w + 1), fontsize=11, color=MUTED, va="top")
            if w + 1 < NWIN:
                best = max(CANDS, key=lambda c: rates[c])
                lead = rates[best] - rates[cur]
                nxt = s["plans"]["ours"][w + 1]
                y0 = 0.33
                rp.text(0, y0, f"Best lead over current: {lead:.2f} points\nMargin for this source: {s['margin']:g} points"
                        f"\n(switching cost measured: {s['cost']:.2f} points)", fontsize=13.5, color=INK, va="top",
                        linespacing=1.55)
                short = lambda c: "default S3-FIFO" if c == DEFAULT else nice(c)  # noqa: E731
                verdict = (f"SWITCH to {short(nxt)}" if nxt != cur else f"STAY on {short(cur)}")
                rp.add_patch(plt.Rectangle((0, -0.02), 1.0, 0.1, color=C_OURS if decide else "#eef3fa", lw=0))
                rp.text(0.03, 0.03, ("Window %d: " % (w + 2)) + verdict, fontsize=13.5, weight="bold",
                        color="white" if decide else C_OURS, va="center")
        # counters
        b = s["hits"]["base"][:pos]
        if pos > W:
            mb = (1 - b[W:]).sum()
            t1 = [((1 - s["hits"][k][W:pos]).sum() / mb - 1) * 100 for k in ("ours", "naive")]
            kw = min(NWIN, (pos - 1) // W + 1)
            fig.text(0.68, 0.115, "Misses vs always S3-FIFO (" + ("window 2" if kw == 2 else f"windows 2 to {kw}") + "):",
                     fontsize=13, color=MUTED)
            fig.text(0.68, 0.065, f"ours {t1[0]:+.1f}%", fontsize=18, weight="bold", color=C_OURS)
            fig.text(0.68, 0.025, f"follow-the-winner {t1[1]:+.1f}%", fontsize=15, weight="bold", color=C_NAIVE)

    cards = {
        "intro": ([("A Shift-Aware Cache Controller: demo", 34, INK),
                   ("A cache controller that watches 17 candidate policies in shadow caches", 19, MUTED),
                   ("and switches the live cache only when the gain beats a margin and the switching cost.", 19, MUTED)],
                  "Simulation replay of real block-storage traces with libCacheSim. Window = 500k requests."),
        "mid": ([("Same controller, larger cache", 30, INK),
                 ("At 10% of the trace's blocks the winner changes from window to window,", 19, MUTED),
                 ("and chasing it costs more than it gains.", 19, MUTED)], None),
        "end": ([("Over all 38 traces (held-out source, windows 2 to 6)", 28, INK),
                 ("1% cache: beats default S3-FIFO by 1.67 points of miss reduction relative to ARC [95% CI 0.50 to 3.49]", 18, INK),
                 ("5% and 10% cache: indistinguishable from default S3-FIFO (-0.34 and -0.57, intervals include zero)", 18, INK),
                 ("The two scenes are examples, chosen to show each behavior.", 17, MUTED)], None)}

    def hold(name, secs, writer):
        card(*cards[name])
        for _ in range(int(secs * a.fps)):
            writer.grab_frame(facecolor=BG)

    if a.frames_only:
        for k, pos, dec in ((0, 250_000, None), (0, 500_000, 1), (0, 2_000_000, None), (1, 1_500_000, 3), (1, 3_000_000, None)):
            draw_scene(k, pos, dec)
            fig.savefig(os.path.join(os.path.dirname(a.video), f"frame_{k}_{pos}.png"), facecolor=BG)
        for n in cards:
            card(*cards[n])
            fig.savefig(os.path.join(os.path.dirname(a.video), f"card_{n}.png"), facecolor=BG)
        return
    writer = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20"])
    with writer.saving(fig, a.video, dpi=120):
        hold("intro", 6, writer)
        for k in range(len(SCENES)):
            if k == 1:
                hold("mid", 5, writer)
            for pos, dec in scene_frames(k):
                draw_scene(k, pos, dec)
                writer.grab_frame(facecolor=BG)
            for _ in range(int(3 * a.fps)):
                writer.grab_frame(facecolor=BG)
        hold("end", 9, writer)
    print("wrote", a.video)


if __name__ == "__main__":
    main()
