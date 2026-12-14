"""History rule plus regret backoff: raise the margin after a switch that did not pay off.

The failure analysis showed that at 5% and 10% caches about half of the margin rule's loss is a switch whose new
policy does worse in the very next window than the policy it replaced, and the rest is switching cost far above the
average the rule plans with. Both are visible to a running controller one window after the switch: the live cache's
hit rate in that window can be compared with the shadow (or exact continuous rate) of the policy it left. If the live
cache did worse, the switch had regret, and the controller doubles its margin plus one point (m -> 2m + 1) for the
rest of the trace. Nothing is tuned for this: the smoother and starting margin per trace are the ones chosen by
history_rules.py on the other trace sources (history_rules_raw*), and the backoff step is fixed.

Plans are built window by window, since each decision after a switch needs the live hit rate of that switch's
window: the prefix is executed with carry (run_plan, staying on the current policy afterwards, which does not change
the earlier windows). A plan that uses CACHEUS, LHD or LeCaR is the mean of 5 runs, also for the regret check.

  python -u scripts/backoff_rule.py --fraction 0.01 --rate 0.05 --out results/real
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
from scripts.history_rules import smooth  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")
OUTLIER = "msr:prxy_0"


def parse_smoother(s):
    kind = "avg" if s.startswith("avg") else "ewma"
    return kind, float(s[len(kind):])


def backoff_plan(dec, cands, kind, p, m0, live_rate, start=DEFAULT, nw=NWIN):
    """live_rate(plan_prefix, w) -> executed hit rate of window w for the plan so far (staying afterwards)"""
    plan, m, regrets = [start], m0, 0
    for w in range(1, nw):
        if w >= 2 and plan[w - 1] != plan[w - 2]:   # a switch at the start of window w-1: did it pay off?
            if live_rate(plan, w - 1) < dec[plan[w - 2]][w - 1]:
                m, regrets = 2 * m + 1, regrets + 1
        sm = {c: smooth(dec[c], w, kind, p) for c in cands}
        best = max(cands, key=lambda c: sm[c])
        plan.append(best if (sm[best] - sm[plan[-1]]) * 100 > m else plan[-1])
    return plan, regrets, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--rate", type=float, default=0.0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr, o = f"{a.fraction:g}", a.out
    sfx = "" if fr == "0.1" else f"_f{fr}"
    rs = "_exact" if a.rate == 0 else f"_r{a.rate:g}"
    tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    hist = pd.read_csv(os.path.join(o, f"history_rules_raw{rs}_f{fr}.csv")).set_index("trace")
    traces = list(tune.index)
    cont = {t: {c: np.array([tune.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS} for t in traces}
    if a.rate == 0:
        dec = cont
    else:
        est = pd.read_csv(os.path.join(o, f"shadow_estimates{sfx}.csv"))
        est = est[np.isclose(est.rate, a.rate)]
        dec = {t: {r["cand"]: np.array([r[f"w{w + 1}"] for w in range(NWIN)])
                   for _, r in est[est.trace == t].iterrows()} for t in traces}
    P = paths()
    memo = {}
    for t in traces:   # executed history plans: reuse
        memo[(t, hist.loc[t, "history_plan"])] = np.array([hist.loc[t, f"history_w{w + 1}"] for w in range(NWIN)])
    ids = {}

    def execute(t, plan):
        key = (t, ">".join(plan))
        if key not in memo:
            if t not in ids:
                ids.clear()
                ids[t] = read_records(P[t], W * NWIN)["id"].tolist()
            n = a.runs if any(q in RAND for q in plan) else 1
            memo[key] = np.mean([run_plan(lcs, ids[t], int(tune.loc[t, "capacity"]), plan) for _ in range(n)], axis=0)
        return memo[key]

    rawp = os.path.join(o, f"backoff_rule_raw{rs}_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    T0 = time.time()
    for t in traces:
        if t in done:
            continue
        kind, p = parse_smoother(hist.loc[t, "smoother"])
        m0 = float(hist.loc[t, "margin_m"])

        def live(plan, w):
            full = plan + [plan[-1]] * (NWIN - len(plan))
            return execute(t, full)[w]
        plan, regrets, m_end = backoff_plan(dec[t], CANDS, kind, p, m0, live)
        hr = execute(t, plan)
        r = {"trace": t, "smoother": hist.loc[t, "smoother"], "margin_start": m0, "margin_end": m_end,
             "regrets": regrets, "plan": ">".join(plan), "switches": sum(plan[w] != plan[w - 1] for w in range(1, NWIN)),
             "history_plan": hist.loc[t, "history_plan"], "history_switches": hist.loc[t, "history_switches"]}
        r.update({f"backoff_w{w + 1}": hr[w] for w in range(NWIN)})
        r.update({f"history_w{w + 1}": hist.loc[t, f"history_w{w + 1}"] for w in range(NWIN)})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {t} regrets {regrets} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows).set_index("trace").loc[traces]

    def rel(t, lab):
        v = np.array([df.loc[t, f"{lab}_w{w + 1}"] for w in range(NWIN)])[1:]
        base = cont[t][DEFAULT][1:]
        return (np.mean(1 - base) - np.mean(1 - v)) / np.mean(1 - cont[t]["ARC"][1:]) * 100

    keep = np.array([t != OUTLIER for t in traces])
    src_lab = "exact per-window rates" if a.rate == 0 else f"{a.rate:.0%}-sampled shadows"
    L = [f"HISTORY RULE WITH REGRET BACKOFF, decisions from {src_lab}, cache {a.fraction:.0%}, 38 traces, executed with "
         f"carry, windows 2-6. Relative miss-ratio reduction vs ARC minus default S3-FIFO (%): mean [95% CI] | median "
         f"| mean without {OUTLIER} | better/worse | switches"]
    res = {}
    for lab in ("history", "backoff"):
        v = np.array([rel(t, lab) for t in traces])
        res[lab] = v
        m, lo, hi = boot(v)
        sw = df["history_switches" if lab == "history" else "switches"].mean()
        L.append(f"  {lab:<8} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | median {np.median(v):+.2f} | w/o outlier "
                 f"{v[keep].mean():+.2f}% | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())} | switches {sw:.2f}")
    d = res["backoff"] - res["history"]
    m, lo, hi = boot(d)
    L.append(f"  backoff minus history: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | traces changed {int((np.abs(d) > 1e-9).sum())}"
             f" | traces with a regret {int((df.regrets > 0).sum())}, regrets in all {int(df.regrets.sum())}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"backoff_rule_summary{rs}_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
