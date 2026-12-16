"""Controller time with 17 vs 6 candidates (native, fixed library), 38 study traces at a 5% cache, no switches
(margin 1000), 3M requests, median ns per request over the live cache alone.

  python scripts/native_cands_cost.py --out results/real
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import paths  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "controller_master")
SIX = "ARC,LRU,LFU,WTinyLFU,Sieve"


def t(p, cap, extra):
    out = subprocess.run([BIN, "--trace", p, "--cap", str(cap), "--window", "500000", "--nwin", "6",
                          "--hashpower", str(max(10, math.ceil(math.log2(cap)) + 1))] + extra,
                         capture_output=True, text=True, check=True).stdout
    d = dict(line.split(" ", 1) for line in out.splitlines())
    return float(d["time_s"]) / int(d["req"]) * 1e9, int(d.get("maxrss_kb", 0)) / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    tune = pd.read_csv(os.path.join(a.out, "s3fifo_tuning_raw_avg_f0.05.csv")).set_index("trace")
    P, rows = paths(), []
    for tr in tune.index:
        cap = int(tune.loc[tr, "capacity"])
        nos = ["--rule", "persist", "--margin", "1000"]
        plain, mp = t(P[tr], cap, ["--plain"])
        full, mf = t(P[tr], cap, nos)
        six, ms = t(P[tr], cap, nos + ["--cands", SIX])
        rows.append({"trace": tr, "plain": plain, "full": full, "six": six, "mb_plain": mp, "mb_full": mf, "mb_six": ms})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out, "native_cands_cost.csv"), index=False)
    txt = (f"CONTROLLER COST, 17 vs 6 candidates (native, fixed library, 38 traces, 5% cache, 3M requests, no switches): "
           f"live cache alone {np.median(d.plain):.0f} ns/request; controller adds {np.median(d.full - d.plain):.0f} ns "
           f"with 17 candidates and {np.median(d.six - d.plain):.0f} ns with 6 (median); peak memory "
           f"{np.median(d.mb_plain):.0f} / {np.median(d.mb_full):.0f} / {np.median(d.mb_six):.0f} MB (median)")
    print(txt)
    open(os.path.join(a.out, "native_cands_cost.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
