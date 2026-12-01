"""How often is the best candidate in one window still the best in the next? (final-report feedback)

Uses the continuous per-window hit rates already in s3fifo_tuning_raw_f{fr}.csv (38 traces, six 500k windows,
17 candidates: 8 S3-FIFO settings + 9 policies). For every pair of consecutive windows (w, w+1), w = 1..5:
  same      last window's winner is still the best (ties count as the same winner; libCacheSim's plain S3FIFO
            and S3FIFO(s=0.1,t=2) are the same configuration, so a tie between them is not a change)
  within1   last window's winner is within 1 hit-rate point of the next window's best
  rank      rank of last window's winner in the next window (1 = best)
  regret    next window's best minus what last window's winner got (hit-rate points); the mean of this is the gap
            between following last window's winner (with free switching) and the per-window ceiling
Reported per cache size and candidate set, with 95% bootstrap intervals over traces (per-trace means first),
and per source.

  python scripts/winner_persistence.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import POL, boot  # noqa: E402
from scripts.s3fifo_tuning import SETTINGS  # noqa: E402

NWIN = 6
EPS = 1e-12
SETS = {"all 17": list(SETTINGS) + POL, "8 S3-FIFO settings": list(SETTINGS), "9 policies": POL}


def per_trace(row, cands):
    H = np.array([[row[f"cont_{c}_w{w + 1}"] for c in cands] for w in range(NWIN)]) * 100  # windows x cands
    out = {"same": [], "within1": [], "rank": [], "regret": []}
    for w in range(NWIN - 1):
        prev = H[w].argmax()
        nxt_best = H[w + 1].max()
        got = H[w + 1][prev]
        out["same"].append(got >= nxt_best - EPS)
        out["within1"].append(got >= nxt_best - 1.0)
        out["rank"].append(1 + int((H[w + 1] > got + EPS).sum()))
        out["regret"].append(nxt_best - got)
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--rates", default="_avg", help="'_avg': randomized policies averaged over 5 continuous runs "
                    "(fix_random_rates.py); '': original prefix-differenced rates")
    a = ap.parse_args()
    L, rows = [], []
    for fr in ("0.01", "0.05", "0.1"):
        d = pd.read_csv(os.path.join(a.out, f"s3fifo_tuning_raw{a.rates}_f{fr}.csv"))
        L.append(f"WINNER PERSISTENCE, cache {float(fr):.0%}, {len(d)} traces, 5 window pairs each; "
                 "mean [95% CI over traces]")
        for name, cands in SETS.items():
            t = pd.DataFrame([dict(trace=r.trace, source=r.source, **per_trace(r, cands)) for _, r in d.iterrows()])
            t["fraction"], t["set"] = float(fr), name
            rows.append(t)
            s = {k: boot(t[k].values) for k in ("same", "within1", "rank", "regret")}
            L.append(f"  {name:<19} same winner {s['same'][0]:.0%} [{s['same'][1]:.0%}, {s['same'][2]:.0%}]; "
                     f"within 1 pt {s['within1'][0]:.0%}; mean rank {s['rank'][0]:.2f}; "
                     f"regret {s['regret'][0]:.2f} pts [{s['regret'][1]:.2f}, {s['regret'][2]:.2f}]")
            if name == "all 17":
                for src, g in t.groupby("source"):
                    L.append(f"      {src:<5} ({len(g):>2}) same {g.same.mean():.0%}, within 1 pt "
                             f"{g.within1.mean():.0%}, regret {g.regret.mean():.2f} pts")
    pd.concat(rows).to_csv(os.path.join(a.out, f"winner_persistence_raw{a.rates}.csv"), index=False)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, f"winner_persistence_summary{a.rates}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
