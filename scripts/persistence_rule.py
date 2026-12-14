"""A rule that estimates, per trace and online, how much of a lead tends to last, and switches only on the expected gain.

The break-even analysis showed that how much of a lead carries into the next window depends mostly on cache size (in
full at 1%, little at 10%). A controller does not need to know the cache size regime: it can measure this on its own
trace from its shadows. At boundary w, over the windows seen so far, it regresses each candidate's lead over default
in a window on its lead in the previous window (pooled over candidates, through the origin, clipped to [0, 1]); this
slope rho is the expected share of a lead that survives. It then applies the history rule to the expected lead:
switch to the smoothed best if rho * (smoothed lead) exceeds the margin. Until 3 windows have been seen rho = 1.

This script is a screen, run on the per-window rates only (exact rates minus the switching cost for each switch, no
carry): the 21 traces with 12M requests, smoother and margin chosen per held-out source as in longer_traces.py,
compared with the margin and history rules scored the same way. Rules that look better here are then executed.

  python scripts/persistence_rule.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import CANDS, DEFAULT  # noqa: E402
from scripts.margin_switcher import MARGINS  # noqa: E402
from scripts.history_rules import SMOOTHERS, smooth  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

NW = 24
SIZES = (0.01, 0.05, 0.1)


def rho_est(rates, upto):
    """slope of next-window lead on lead, over windows 0..upto-1, pooled over candidates"""
    if upto < 3:
        return 1.0
    x, y = [], []
    for c in CANDS:
        if c == DEFAULT:
            continue
        lead = rates[c][:upto] - rates[DEFAULT][:upto]
        x += list(lead[:-1])
        y += list(lead[1:])
    x, y = np.array(x), np.array(y)
    den = float(np.dot(x, x))
    return float(np.clip(np.dot(x, y) / den, 0, 1)) if den > 0 else 1.0


def plan_of(rates, kind, p, m, persist):
    plan = [DEFAULT]
    for w in range(1, NW):
        sm = {c: smooth(rates[c], w, kind, p) for c in CANDS}
        best = max(CANDS, key=lambda c: sm[c])
        lead = (sm[best] - sm[plan[-1]]) * 100
        if persist:
            lead *= rho_est(rates, w)
        plan.append(best if lead > m else plan[-1])
    return plan


def score(xr, plan, cost):
    return np.mean([xr[plan[w]][w] - cost / 100 * (plan[w] != plan[w - 1]) for w in range(1, NW)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    raw = pd.read_csv(os.path.join(a.out, "longer_traces_raw.csv")).copy()
    get = lambda r, k, c: np.array([r[f"{k}_{c}_w{w + 1}"] for w in range(NW)])  # noqa: E731
    src = lambda t: t.split(":")[0]  # noqa: E731
    L = ["PERSISTENCE-WEIGHTED HISTORY RULE, screen on per-window rates (exact rates minus switching cost, no carry), 21 "
         "traces with 12M requests, leave-one-source-out. Gain over default S3-FIFO in % of ARC's misses, mean [95% CI]"]
    rows = []
    for f in SIZES:
        R = raw[np.isclose(raw["size"], f)].set_index("trace")
        sw = pd.read_csv(os.path.join(a.out, f"switching_raw_avg_f{f:g}.csv")).set_index("trace")
        for kind_d in ("x", "s"):
            for held in sorted({src(t) for t in R.index}):
                train = [t for t in R.index if src(t) != held]
                cs = []
                for t in sw.index:
                    if src(t) == held:
                        continue
                    pl = sw.loc[t, "plan"].split(">")
                    cs += [sw.loc[t, f"cont_{pl[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
                           for w in range(1, 6) if pl[w] != pl[w - 1]]
                cost = max(0.0, float(np.mean(cs))) * 100
                D = {t: {c: get(R.loc[t], kind_d, c) for c in CANDS} for t in R.index}
                X = {t: {c: get(R.loc[t], "x", c) for c in CANDS} for t in R.index}
                best = {}
                for name, grid in (("margin", [("avg", 1, m, False) for m in MARGINS]),
                                   ("history", [(k, q, m, False) for k, q in SMOOTHERS for m in MARGINS]),
                                   ("persist", [(k, q, m, True) for k, q in SMOOTHERS for m in MARGINS])):
                    sc = {g: np.mean([score(X[t], plan_of(D[t], *g), cost) for t in train]) for g in grid}
                    best[name] = max(sc, key=lambda g: (sc[g], g[2]))
                for t in [t for t in R.index if src(t) == held]:
                    m_arc = np.mean(1 - X[t]["ARC"][1:])
                    base = np.mean(X[t][DEFAULT][1:])
                    r = {"trace": t, "size": f, "est": "exact" if kind_d == "x" else "shadow5"}
                    for name, g in best.items():
                        pl = plan_of(D[t], *g)
                        r[name] = (score(X[t], pl, cost) - base) / m_arc * 100
                        r[f"{name}_switches"] = sum(pl[w] != pl[w - 1] for w in range(1, NW))
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "persistence_rule_screen.csv"), index=False)
    for f in SIZES:
        L.append(f"  cache {f:.0%}")
        for e in ("exact", "shadow5"):
            g = df[(df["size"] == f) & (df.est == e)]
            for name in ("margin", "history", "persist"):
                m, lo, hi = boot(g[name].values)
                L.append(f"    {e:<7} {name:<8} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | better/worse "
                         f"{int((g[name] > 1e-9).sum())}/{int((g[name] < -1e-9).sum())} | switches "
                         f"{g[f'{name}_switches'].mean():.1f}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, "persistence_rule_screen.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
