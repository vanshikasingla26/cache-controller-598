"""Freeze the decision rules before any new trace is looked at.

Writes results/real/frozen_rules.json: for each cache size and decision source (exact rates, 5% shadows), the
margin, smoother and switching cost of the margin, history and persistence rules, chosen on ALL 21 traces with 12M
requests (24 windows of 500k) exactly as longer_traces.py chooses them per held-out source, and the switching cost
measured on all 38 main-study traces. The file is committed before new traces are added; confirm_new_traces.py
applies it unchanged, with no re-tuning on the new traces.

  python scripts/freeze_rules.py --out results/real
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import CANDS  # noqa: E402
from scripts.margin_switcher import MARGINS  # noqa: E402
from scripts.history_rules import SMOOTHERS  # noqa: E402
from scripts.longer_traces import history, reactive  # noqa: E402

NW = 24
SIZES = (0.01, 0.05, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    raw = pd.read_csv(os.path.join(a.out, "longer_traces_raw.csv"))
    get = lambda r, k, c: np.array([r[f"{k}_{c}_w{w + 1}"] for w in range(NW)])  # noqa: E731
    frozen = {"window": 500000, "trace_requests": 12000000, "candidates": list(CANDS), "shadow_rate": 0.05,
              "trained_on": sorted(raw.trace.unique().tolist()), "rules": {}}
    for f in SIZES:
        sw = pd.read_csv(os.path.join(a.out, f"switching_raw_avg_f{f:g}.csv")).set_index("trace")
        cs = []
        for t in sw.index:
            pl = sw.loc[t, "plan"].split(">")
            cs += [sw.loc[t, f"cont_{pl[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"] for w in range(1, 6) if pl[w] != pl[w - 1]]
        cost = max(0.0, float(np.mean(cs))) * 100
        R = raw[np.isclose(raw["size"], f)].set_index("trace")

        def score(plans_of):
            return np.mean([np.mean([get(R.loc[t], "x", p[w])[w] - cost / 100 * (p[w] != p[w - 1]) for w in range(1, NW)])
                            for t in R.index for p in [plans_of(t)]])
        for kind, lab in (("x", "exact"), ("s", "shadow5")):
            dec = {t: {c: get(R.loc[t], kind, c) for c in CANDS} for t in R.index}
            sc = {m: score(lambda t: reactive(dec[t], CANDS, m, nw=NW)) for m in MARGINS}
            m_b = max(MARGINS, key=lambda m: (sc[m], m))
            hs = {(k, q, m): score(lambda t: history(dec[t], CANDS, k, q, m, nw=NW)) for k, q in SMOOTHERS for m in MARGINS}
            h_b = max(hs, key=lambda x: (hs[x], x[2], -SMOOTHERS.index((x[0], x[1]))))
            ps = {(k, q, m): score(lambda t: history(dec[t], CANDS, k, q, m, nw=NW, persist=True))
                  for k, q in SMOOTHERS for m in MARGINS}
            p_b = max(ps, key=lambda x: (ps[x], x[2]))
            frozen["rules"][f"{f:g}_{lab}"] = {
                "switch_cost_points": round(cost, 4),
                "margin": {"margin": m_b},
                "history": {"smoother": h_b[0], "param": h_b[1], "margin": h_b[2]},
                "persist": {"smoother": p_b[0], "param": p_b[1], "margin": p_b[2]}}
            print(f, lab, frozen["rules"][f"{f:g}_{lab}"], flush=True)
    with open(os.path.join(a.out, "frozen_rules.json"), "w") as fh:
        json.dump(frozen, fh, indent=1)


if __name__ == "__main__":
    main()
