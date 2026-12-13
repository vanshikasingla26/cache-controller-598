"""Margin rule with decisions from several past windows instead of only the last one.

The margin rule (margin_switcher.py, sampled_rules.py) looks at the last window only: it moves to that window's best
candidate if its lead over the current choice exceeds a margin. A one-window lead is noisy, especially with sampled
shadows, so some switches are made on a lead that does not last. Here the rule ranks candidates by a smoothed hit
rate instead:
  avg h     mean hit rate over the last h windows (h = 1 is the plain margin rule)
  ewma a    exponentially weighted mean, weight a on the newest window
The smoother and the margin are chosen together per held-out source on the other three sources (leave-one-source-out),
scoring each pair's plans with the exact rates minus the measured switching cost, as in margin_switcher.py.
Decisions come from exact per-window rates (--rate 0) or from the hash-sampled shadows (--rate 0.01 or 0.05).
Plans are executed with carry mechanics (run_plan); a plan that uses CACHEUS, LHD or LeCaR is the mean of 5 runs.
Plans already executed by margin_switcher.py and sampled_rules.py are reused.

Besides the executed result of the chosen rule, the summary lists every smoother at its own best margin, scored the
cheap way (exact rates minus switching cost, all 38 traces), to show which smoothers help at all.

  python -u scripts/history_rules.py --fraction 0.01 --rate 0.05 --out results/real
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
from scripts.s3fifo_tuning import NWIN, W, run_plan  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.margin_switcher import MARGINS  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")
OUTLIER = "msr:prxy_0"
SMOOTHERS = [("avg", 1), ("avg", 2), ("avg", 3), ("ewma", 0.5), ("ewma", 0.3)]


def smooth(x, upto, kind, p):
    """Smoothed value of x over windows 0..upto-1 (the windows already seen)."""
    seen = x[:upto]
    if kind == "avg":
        return float(np.mean(seen[-int(p):]))
    s = seen[0]
    for v in seen[1:]:
        s = p * v + (1 - p) * s
    return float(s)


def history_plan(rates, cands, kind, p, m):
    plan = [DEFAULT]
    for w in range(1, NWIN):
        sm = {c: smooth(rates[c], w, kind, p) for c in cands}
        best = max(cands, key=lambda c: sm[c])
        lead = (sm[best] - sm[plan[-1]]) * 100
        plan.append(best if lead > m else plan[-1])
    return plan


def name(kind, p):
    return f"{kind}{p:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--rate", type=float, default=0.0, help="0 = exact rates; else shadow sampling rate")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr, o = f"{a.fraction:g}", a.out
    sfx = "" if fr == "0.1" else f"_f{fr}"
    rs = "_exact" if a.rate == 0 else f"_r{a.rate:g}"
    tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
    mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace")
    traces = list(tune.index)
    cont = {t: {c: np.array([tune.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS} for t in traces}
    if a.rate == 0:
        dec = cont
    else:
        est = pd.read_csv(os.path.join(o, f"shadow_estimates{sfx}.csv"))
        est = est[np.isclose(est.rate, a.rate)]
        dec = {t: {r["cand"]: np.array([r[f"w{w + 1}"] for w in range(NWIN)])
                   for _, r in est[est.trace == t].iterrows()} for t in traces}
    src = {t: t.split(":")[0] for t in traces}
    P = paths()

    memo = {}

    def remember(t, plan, vals):
        memo.setdefault((t, plan), np.asarray(vals, dtype=float))

    for t in traces:
        remember(t, mg.loc[t, "plan"], [mg.loc[t, f"margin_w{w + 1}"] for w in range(NWIN)])
        remember(t, ">".join([DEFAULT] * NWIN), cont[t][DEFAULT])
        for k in ("hybrid", "polswitch"):
            remember(t, tune.loc[t, f"{k}_plan"], [tune.loc[t, f"{k}_w{w + 1}"] for w in range(NWIN)])
    for r_s in ("", "_r0.05"):
        p_ = os.path.join(o, f"sampled_rules_raw{r_s}_f{fr}.csv")
        if os.path.exists(p_):
            for _, r in pd.read_csv(p_).iterrows():
                for k in ("retune", "follow", "margin"):
                    remember(r["trace"], r[f"{k}_plan"], [r[f"{k}_w{w + 1}"] for w in range(NWIN)])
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

    def cheap(ts, kind, p, m, cost):   # exact rates minus switching cost, windows 2-6
        return np.mean([np.mean([cont[t][pl[w]][w] - cost * (pl[w] != pl[w - 1]) for w in range(1, NWIN)])
                        for t in ts for pl in [history_plan(dec[t], CANDS, kind, p, m)]])

    rawp = os.path.join(o, f"history_rules_raw{rs}_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    info, T0 = [], time.time()
    for held in sorted(set(src.values())):
        train = [t for t in traces if src[t] != held]
        cost = switch_cost(train)
        grid = {(k, p, m): cheap(train, k, p, m, cost) for k, p in SMOOTHERS for m in MARGINS}
        k_s, p_s, m_s = max(grid, key=lambda x: (grid[x], x[2], -SMOOTHERS.index((x[0], x[1]))))
        m1 = max(MARGINS, key=lambda m: (grid[("avg", 1, m)], m))
        info.append(f"held-out {held}: cost {cost * 100:.2f} pts, chosen {name(k_s, p_s)} margin {m_s:g} "
                    f"(train score {grid[(k_s, p_s, m_s)] * 100:.3f} vs plain margin {m1:g}: "
                    f"{grid[('avg', 1, m1)] * 100:.3f})")
        for t in [t for t in traces if src[t] == held and t not in done]:
            r = {"trace": t, "source": held, "smoother": name(k_s, p_s), "margin_m": m_s, "plain_m": m1}
            for lab, pl in (("history", history_plan(dec[t], CANDS, k_s, p_s, m_s)),
                            ("plain", history_plan(dec[t], CANDS, "avg", 1, m1))):
                hr = execute(t, pl)
                r[f"{lab}_plan"] = ">".join(pl)
                r[f"{lab}_switches"] = sum(pl[w] != pl[w - 1] for w in range(1, NWIN))
                r.update({f"{lab}_w{w + 1}": hr[w] for w in range(NWIN)})
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {t} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows).set_index("trace")

    def metrics(t, v):
        base = cont[t][DEFAULT][1:]
        m_arc = np.mean(1 - cont[t]["ARC"][1:])
        v = np.asarray(v)[1:]
        return (np.mean(1 - base) - np.mean(1 - v)) / m_arc * 100, np.mean(v - base) * 100

    keep = np.array([t != OUTLIER for t in traces])
    src_lab = "exact per-window rates" if a.rate == 0 else f"{a.rate:.0%}-sampled shadows"
    L = [f"MARGIN RULE WITH HISTORY, decisions from {src_lab}, cache {a.fraction:.0%}, 38 traces, leave-one-source-out "
         "(smoother and margin chosen on the other sources), executed with carry, windows 2-6. Relative miss-ratio "
         f"reduction vs ARC minus default S3-FIFO (%): mean [95% CI] | median | mean without {OUTLIER} | hit-rate "
         "points | better/worse | switches"]
    for lab in ("plain", "history"):
        rel, pts = map(np.array, zip(*[metrics(t, [df.loc[t, f"{lab}_w{w + 1}"] for w in range(NWIN)]) for t in traces]))
        m, lo, hi = boot(rel)
        L.append(f"  {lab:<8} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | median {np.median(rel):+.2f} | w/o outlier "
                 f"{rel[keep].mean():+.2f}% | {pts.mean():+.2f} pts | {int((rel > 1e-9).sum())}/{int((rel < -1e-9).sum())}"
                 f" | switches {df[f'{lab}_switches'].mean():.2f}")
    d = np.array([metrics(t, [df.loc[t, f"history_w{w + 1}"] for w in range(NWIN)])[0]
                  - metrics(t, [df.loc[t, f"plain_w{w + 1}"] for w in range(NWIN)])[0] for t in traces])
    m, lo, hi = boot(d)
    L.append(f"  history minus plain: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | traces changed {int((np.abs(d) > 1e-9).sum())}")
    L.append("Each smoother at its best margin on all 38 traces, cheap score (exact rates minus switching cost, no "
             "carry), hit-rate points vs default S3-FIFO (in-sample, for comparison only):")
    cost_all = switch_cost(traces)
    base_all = np.mean([np.mean(cont[t][DEFAULT][1:]) for t in traces])
    for k, p in SMOOTHERS:
        best_m = max(MARGINS, key=lambda mm: cheap(traces, k, p, mm, cost_all))
        L.append(f"  {name(k, p):<8} margin {best_m:g}: {(cheap(traces, k, p, best_m, cost_all) - base_all) * 100:+.3f} pts")
    L += info
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"history_rules_summary{rs}_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
