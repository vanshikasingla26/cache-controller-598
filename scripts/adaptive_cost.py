"""Cost of in-place tuning: time per request and peak memory of adaptive S3-FIFO (wide grid, 5% shadows) against
static S3-FIFO, same implementation, 38 study traces at a 5% cache, first 3M requests (6 windows), requests in
memory, single thread. Medians over traces.

  python scripts/adaptive_cost.py --out results/real
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import paths  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")


def run(p, cap, extra):
    out = subprocess.run([BIN, "--trace", p, "--cap", str(cap), "--window", "500000", "--nwin", "6"] + extra,
                         capture_output=True, text=True, check=True).stdout
    d = dict(line.split(" ", 1) for line in out.splitlines())
    return float(d["time_s"]) / int(d["req"]) * 1e9, int(d["maxrss_kb"]) / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    tune = pd.read_csv(os.path.join(a.out, "s3fifo_tuning_raw_avg_f0.05.csv")).set_index("trace")
    rows = []
    for t in tune.index:
        cap = int(tune.loc[t, "capacity"])
        s_ns, s_mb = run(paths()[t], cap, ["--static", "0.1", "2"])
        a_ns, a_mb = run(paths()[t], cap, ["--wide", "--alpha", "0.3"])
        rows.append({"trace": t, "static_ns": s_ns, "adaptive_ns": a_ns, "static_mb": s_mb, "adaptive_mb": a_mb})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out, "adaptive_cost.csv"), index=False)
    txt = (f"ADAPTIVE S3-FIFO COST (38 study traces, 5% cache, 3M requests, single thread; another job ran on the second "
           f"core): static S3-FIFO {np.median(d.static_ns):.0f} ns/request, adaptive {np.median(d.adaptive_ns):.0f} "
           f"ns/request (median; +{np.median(d.adaptive_ns - d.static_ns):.0f} ns); peak memory {np.median(d.static_mb):.0f} "
           f"vs {np.median(d.adaptive_mb):.0f} MB (median, including the 24 MB request array)")
    print(txt)
    open(os.path.join(a.out, "adaptive_cost.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
