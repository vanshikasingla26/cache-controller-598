"""Measured per-request cost of shadows for ALL 17 candidates (final report: replaces the linear extrapolation
from six), with the same method as shadow_overhead.py: native libCacheSim, first 3M requests, one-time setup
subtracted (time on the trace minus time on a 1-request trace), minimum of 3 runs, summed over candidates and
divided by the same quantity for ARC alone. Cache sizes 1% and 10% of unique blocks, sampling rates 1% and 5%
(miniature cache scaled by the rate, at least 50 blocks as in the switcher). Randomized policies vary in speed
from run to run as well; the minimum of 3 runs is used for every candidate.

  python scripts/shadow_overhead17.py --out results/real
"""
import argparse
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.cost_aware_switcher import CANDS, paths  # noqa: E402
from scripts.hybrid_selector import sample_mask  # noqa: E402
from scripts.shadow_overhead import TRACES, run  # noqa: E402

MIN_MINI = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    P, rows = paths(), []
    with tempfile.TemporaryDirectory() as tmp:
        for fr in ("0.01", "0.1"):
            tune = pd.read_csv(os.path.join(a.out, f"s3fifo_tuning_raw_f{fr}.csv")).set_index("trace")
            for t in TRACES:
                rec = read_records(P[t], 3_000_000)
                cap = int(tune.loc[t, "capacity"])
                full, one, sub = (os.path.join(tmp, x) for x in ("f.bin", "one.bin", "s.bin"))
                rec.tofile(full)
                rec[:1].tofile(one)
                arc = run(lcs, full, "ARC", cap) - run(lcs, one, "ARC", cap)
                r = {"fraction": float(fr), "trace": t, "arc_s": arc}
                for rate in (0.01, 0.05):
                    eff = max(rate, min(1.0, MIN_MINI / cap))
                    rec[sample_mask(rec["id"], eff)].tofile(sub)
                    c = max(1, int(round(cap * eff)))
                    r[f"rate{rate:g}_eff"] = eff
                    r[f"mini{rate:g}_17_s"] = sum(max(0.0, run(lcs, sub, x, c) - run(lcs, one, x, c)) for x in CANDS)
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out, "shadow_overhead17.csv"), index=False)
    L = ["MEASURED SHADOW COST, ALL 17 CANDIDATES, relative to ARC's own per-request work (setup subtracted, "
         f"{len(TRACES)} traces, minimum of 3 runs)"]
    for fr, g in d.groupby("fraction"):
        L.append(f"  cache {fr:.0%}: ARC {g.arc_s.mean() / 3e6 * 1e9:.0f} ns/request; 17 shadows at 1% "
                 f"{(g['mini0.01_17_s'] / g.arc_s).mean():.2f}x, at 5% {(g['mini0.05_17_s'] / g.arc_s).mean():.2f}x")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, "shadow_overhead17.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
