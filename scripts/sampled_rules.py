"""The reactive rules with decisions from 1%-sampled shadows (final report).

The tuning table, the margin rule and the switch-or-stay classifier decide from exact per-window hit rates of every
candidate. A deployed controller would only have the miniature-simulation estimates (shadow_estimates*.csv: each
candidate on a 1% hash sample of block IDs with the cache scaled by the same factor, raised so the miniature cache
holds at least 50 blocks). Here the reactive rules decide from those estimates instead:
  retune     last window's best of the 8 S3-FIFO settings
  follow     last window's best of all 17 candidates (margin 0)
  margin     move to last window's best of all 17 only if its ESTIMATED lead over the current choice exceeds a
             margin; the margin is chosen per held-out source on the other three sources, scoring each margin's
             plans with the exact rates minus the measured switching cost (as margin_switcher.py)
All rules start on default S3-FIFO. Plans are executed with carry mechanics (run_plan); a plan that uses CACHEUS,
LHD or LeCaR is the mean of 5 executions. Plans already executed for margin_switcher_raw_avg or the tuning table
are reused. Summary: mean [95% CI], median, mean without msr:prxy_0 (W-TinyLFU beats S3-FIFO there by 25 hit-rate
points, so this one trace moves the mean) and hit-rate points, for exact-shadow and sampled-shadow decisions side by side.

  python -u scripts/sampled_rules.py --fraction 0.01 --out results/real
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.s3fifo_tuning import NWIN, SETTINGS, W, run_plan  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.margin_switcher import MARGINS  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")
OUTLIER = "msr:prxy_0"


def reactive(rates, cands, m=0.0):
    plan = [DEFAULT]
    for w in range(1, NWIN):
        best = max(cands, key=lambda c: rates[c][w - 1])
        lead = (rates[best][w - 1] - rates[plan[-1]][w - 1]) * 100
        plan.append(best if lead > m else plan[-1])
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--rate", type=float, default=0.01, help="shadow sampling rate")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--k", type=int, default=0, help="if > 0: shadow only default S3-FIFO plus the k-1 most "
                    "frequent per-window winners on the training sources (cheaper controller)")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr = f"{a.fraction:g}"
    o = a.out
    rs = ("" if np.isclose(a.rate, 0.01) else f"_r{a.rate:g}") + (f"_k{a.k}" if a.k else "")
    sfx = "" if fr == "0.1" else f"_f{fr}"
    tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
    mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace")
    est = pd.read_csv(os.path.join(o, f"shadow_estimates{sfx}.csv"))
    est = est[np.isclose(est.rate, a.rate)]
    traces = list(tune.index)
    cont = {t: {c: np.array([tune.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS} for t in traces}
    mini = {t: {r["cand"]: np.array([r[f"w{w + 1}"] for w in range(NWIN)]) for _, r in est[est.trace == t].iterrows()}
            for t in traces}
    src = {t: t.split(":")[0] for t in traces}
    P = paths()

    memo = {}
    for t in traces:   # executions that already exist (averaged where they use a randomized policy)
        memo[(t, mg.loc[t, "plan"])] = np.array([mg.loc[t, f"margin_w{w + 1}"] for w in range(NWIN)])
        for k in ("hybrid", "polswitch"):
            memo.setdefault((t, tune.loc[t, f"{k}_plan"]), np.array([tune.loc[t, f"{k}_w{w + 1}"] for w in range(NWIN)]))
        memo[(t, ">".join([DEFAULT] * NWIN))] = cont[t][DEFAULT]
    ids_cache = {}

    def execute(t, plan):
        key = (t, ">".join(plan))
        if key not in memo:
            if t not in ids_cache:
                ids_cache.clear()
                ids_cache[t] = read_records(P[t], W * NWIN)["id"].tolist()
            n = a.runs if any(p in RAND for p in plan) else 1
            memo[key] = np.mean([run_plan(lcs, ids_cache[t], int(tune.loc[t, "capacity"]), plan) for _ in range(n)], axis=0)
        return memo[key]

    def switch_cost(ts):
        cs = []
        for t in ts:
            plan = sw.loc[t, "plan"].split(">")
            cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
                   for w in range(1, NWIN) if plan[w] != plan[w - 1]]
        return max(0.0, float(np.mean(cs)))

    rawp = os.path.join(o, f"sampled_rules_raw{rs}_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    info, T0 = [], time.time()
    for held in sorted(set(src.values())):
        train = [t for t in traces if src[t] != held]
        cost = switch_cost(train)

        if a.k:
            wins = pd.Series([max(CANDS, key=lambda c: cont[t][c][w]) for t in train for w in range(NWIN)])
            pool = [DEFAULT] + [c for c in wins.value_counts().index if c != DEFAULT][:a.k - 1]
        else:
            pool = CANDS
        settings = [c for c in pool if c in SETTINGS] or [DEFAULT]

        def score(m):
            return np.mean([np.mean([cont[t][p[w]][w] - cost * (p[w] != p[w - 1]) for w in range(1, NWIN)])
                            for t in train for p in [reactive(mini[t], pool, m)]])
        sc = {m: score(m) for m in MARGINS}
        m_star = max(MARGINS, key=lambda m: (sc[m], m))
        info.append(f"held-out {held}: cost {cost * 100:.2f} pts, margin {m_star:g} pts (sampled-shadow decisions)"
                    + (f"; candidates {pool}" if a.k else ""))
        for t in [t for t in traces if src[t] == held and t not in done]:
            plans = {"retune": reactive(mini[t], settings), "follow": reactive(mini[t], pool),
                     "margin": reactive(mini[t], pool, m_star)}
            r = {"trace": t, "source": held, "margin_m": m_star}
            for k, p in plans.items():
                hr = execute(t, p)
                r[f"{k}_plan"] = ">".join(p)
                r[f"{k}_switches"] = sum(p[w] != p[w - 1] for w in range(1, NWIN))
                r.update({f"{k}_w{w + 1}": hr[w] for w in range(NWIN)})
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {t} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows).set_index("trace")

    ws = range(1, NWIN)

    def metrics(t, v):
        base = cont[t][DEFAULT][1:]
        m_arc = np.mean(1 - cont[t]["ARC"][1:])
        v = np.asarray(v)[1:]
        return (np.mean(1 - base) - np.mean(1 - v)) / m_arc * 100, np.mean(v - base) * 100

    exact = {"retune": lambda t: [tune.loc[t, f"retune_w{w + 1}"] for w in range(NWIN)],
             "follow": lambda t: [tune.loc[t, f"hybrid_w{w + 1}"] for w in range(NWIN)],
             "margin": lambda t: [mg.loc[t, f"margin_w{w + 1}"] for w in range(NWIN)]}
    L = [f"REACTIVE RULES WITH {a.rate:.0%}-SAMPLED SHADOWS vs EXACT SHADOWS, cache {a.fraction:.0%}, 38 traces, "
         "leave-one-source-out, windows 2-6. Relative miss-ratio reduction vs ARC minus default S3-FIFO (%): mean "
         f"[95% CI] | median | mean without {OUTLIER} [95% CI] | hit-rate points (mean) | better/worse | switches"]
    for k in ("retune", "follow", "margin"):
        for lab, get in (("exact  ", exact[k]), ("sampled", lambda t, k=k: [df.loc[t, f"{k}_w{w + 1}"] for w in range(NWIN)])):
            rel, pts = zip(*[metrics(t, get(t)) for t in traces])
            rel, pts = np.array(rel), np.array(pts)
            keep = np.array([t != OUTLIER for t in traces])
            m, lo, hi = boot(rel)
            m2, lo2, hi2 = boot(rel[keep])
            sw_n = (df[f"{k}_switches"].mean() if lab == "sampled" else np.nan)
            L.append(f"  {k:<7} {lab} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | median {np.median(rel):+.2f} | w/o outlier "
                     f"{m2:+.2f}% [{lo2:+.2f}, {hi2:+.2f}] | {pts.mean():+.2f} pts | {int((rel > 1e-9).sum())}/"
                     f"{int((rel < -1e-9).sum())}" + (f" | switches {sw_n:.2f}" if lab == "sampled" else ""))
    L += info
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"sampled_rules_summary{rs}_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
