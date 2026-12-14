"""Can a controller predict what a switch will cost before making it?

The failure analysis showed that at 5% and 10% caches much of the margin rule's loss is switches that cost far more
than the average cost the rule plans with. A running controller already has a cheap signal for this in its shadows:
at the window boundary, compare what the current policy's shadow holds with what the target policy's shadow holds.
If the target would keep mostly the same blocks, carrying the resident blocks over leaves the new cache close to warm;
if the two hold different blocks, the new policy starts far from its own steady state.

  overlap = |resident(current shadow) & resident(target shadow)| / |resident(target shadow)|

computed on the 5% hash-sampled miniature caches (the same ones used for the hit-rate estimates). It is compared
with the measured cost of every executed switch in the study: executed hit rate in the switch window minus the
target policy's continuous hit rate in that window (margin rule exact and 5%-shadow plans, follow-the-winner and
re-tuning plans, all three cache sizes). Only switches out of a policy that had run for at least one full window are
used, so the current shadow stands for the live cache. Reported: Spearman correlation of cost with overlap, with the
size of the lead, and a leave-one-source-out linear fit cost ~ a + b * (1 - overlap) against the constant average
cost (mean absolute error).

  python -u scripts/switch_cost_predictor.py --out results/real
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, make  # noqa: E402
from scripts.cost_aware_switcher import CANDS, paths  # noqa: E402
from scripts.hybrid_selector import sample_mask  # noqa: E402
from scripts.switcher_v2 import MIN_MINI  # noqa: E402

RATE = 0.05


def boundary_sets(lcs, ids, cap):
    """resident sets of each candidate's miniature cache at the end of windows 1..NWIN-1"""
    R = lcs.Request
    arr = np.asarray(ids, dtype=np.uint64)
    rate = max(RATE, MIN_MINI / cap)
    m = sample_mask(arr, rate)
    c = max(MIN_MINI, int(round(cap * rate)))
    out = {}
    for k in CANDS:
        cache, seen, sets = make(lcs, k, c), set(), []
        for w in range(NWIN - 1):
            sel = arr[w * W:(w + 1) * W][m[w * W:(w + 1) * W]].tolist()
            for o in sel:
                cache.get(R(obj_size=1, obj_id=o))
            seen.update(sel)
            sets.append({o for o in seen if cache.find(R(obj_size=1, obj_id=o), False) is not None})
        out[k] = sets
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    o, P = a.out, paths()
    sw_rows = []
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        plans = []
        mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv"))
        plans += [(r.trace, r.plan, [getattr(r, f"margin_w{w + 1}") for w in range(NWIN)]) for r in mg.itertuples()]
        for k in ("hybrid", "polswitch"):
            plans += [(t, tune.loc[t, f"{k}_plan"], [tune.loc[t, f"{k}_w{w + 1}"] for w in range(NWIN)])
                      for t in tune.index]
        sr = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_f{fr}.csv"))
        for k in ("follow", "retune", "margin"):
            plans += [(r["trace"], r[f"{k}_plan"], [r[f"{k}_w{w + 1}"] for w in range(NWIN)]) for _, r in sr.iterrows()]
        seen = set()
        for t, plan, ex in plans:
            if (t, plan) in seen:
                continue
            seen.add((t, plan))
            p = plan.split(">")
            for w in range(1, NWIN):
                if p[w] != p[w - 1] and (w == 1 or p[w - 1] == p[w - 2]):
                    cont_to = tune.loc[t, f"cont_{p[w]}_w{w + 1}"]
                    sw_rows.append({"size": fr, "trace": t, "w": w, "frm": p[w - 1], "to": p[w],
                                    "cost": (cont_to - ex[w]) * 100,
                                    "lead_prev": (tune.loc[t, f"cont_{p[w]}_w{w}"] - tune.loc[t, f"cont_{p[w - 1]}_w{w}"]) * 100,
                                    "capacity": int(tune.loc[t, "capacity"])})
    sw = pd.DataFrame(sw_rows).drop_duplicates(["size", "trace", "w", "frm", "to"])
    print(f"{len(sw)} switches", flush=True)
    setp = os.path.join(o, "switch_cost_overlap.csv")
    have = pd.read_csv(setp) if os.path.exists(setp) else pd.DataFrame(columns=["size", "trace", "w", "frm", "to", "overlap"])
    have["size"] = have["size"].astype(str).map(lambda x: f"{float(x):g}") if len(have) else have["size"]
    done = {(str(r.size), r.trace) for r in have.itertuples()}
    rows, T0 = have.to_dict("records"), time.time()
    for (fr, t), g in sw.groupby(["size", "trace"]):
        if (fr, t) in done:
            continue
        ids = read_records(P[t], W * NWIN)["id"].tolist()
        sets = boundary_sets(lcs, ids, int(g.capacity.iloc[0]))
        for r in g.itertuples():
            s_from, s_to = sets[r.frm][r.w - 1], sets[r.to][r.w - 1]
            rows.append({"size": fr, "trace": t, "w": r.w, "frm": r.frm, "to": r.to,
                         "overlap": len(s_from & s_to) / max(len(s_to), 1)})
        pd.DataFrame(rows).to_csv(setp, index=False)
        print(f"  {t} {fr} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    ov = pd.DataFrame(rows)
    ov["size"] = ov["size"].astype(str).map(lambda x: f"{float(x):g}")
    sw["size"] = sw["size"].map(lambda x: f"{float(x):g}")
    d = sw.merge(ov, on=["size", "trace", "w", "frm", "to"])
    d["src"] = d.trace.str.split(":").str[0]
    d.to_csv(os.path.join(o, "switch_cost_predictor.csv"), index=False)

    L = ["PREDICTING SWITCHING COST FROM SHADOW OVERLAP. Cost = target's continuous hit rate minus executed hit rate in "
         "the switch window (points); overlap = share of the target shadow's blocks also in the current shadow (5% "
         "sample) at the boundary. Spearman rho with p-value; leave-one-source-out fit cost ~ a + b*(1-overlap) vs "
         "the constant training mean, mean absolute error in points."]
    for fr in ("0.01", "0.05", "0.1", "all"):
        g = d if fr == "all" else d[d["size"] == fr]
        r1, p1 = spearmanr(g.overlap, g.cost)
        r2, p2 = spearmanr(g.lead_prev, g.cost)
        e_c, e_f = [], []
        for s in g.src.unique():
            tr, te = g[g.src != s], g[g.src == s]
            b, a0 = np.polyfit(1 - tr.overlap, tr.cost, 1)
            e_f += list(np.abs(te.cost - (a0 + b * (1 - te.overlap))))
            e_c += list(np.abs(te.cost - tr.cost.mean()))
        b, a0 = np.polyfit(1 - g.overlap, g.cost, 1)
        q = pd.qcut(g.overlap, 4, duplicates="drop")
        quart = " | ".join(f"{iv.left:.2f}-{iv.right:.2f}: {c:.2f}" for iv, c in g.groupby(q, observed=True).cost.mean().items())
        L.append(f"  cache {fr if fr == 'all' else f'{float(fr):.0%}'}: {len(g)} switches, mean cost {g.cost.mean():.2f}, "
                 f"overlap median {g.overlap.median():.2f}")
        L.append(f"    rho(cost, overlap) {r1:+.2f} (p {p1:.1g}); rho(cost, lead in previous window) {r2:+.2f} (p {p2:.1g})")
        L.append(f"    fit on all: cost = {a0:.2f} + {b:.2f}*(1-overlap); LOSO MAE {np.mean(e_f):.2f} vs constant {np.mean(e_c):.2f}")
        L.append(f"    mean cost by overlap quartile: {quart}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "switch_cost_predictor.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
