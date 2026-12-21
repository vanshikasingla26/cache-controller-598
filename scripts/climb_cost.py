"""Cost of the three S3-FIFO variants (fixed, 15-setting grid, hill climber), all with --compat 7, at a 5% cache on
6 new traces (2 each from Alibaba, CloudPhysics and Tencent, the first two by name). Single thread, time of the replay
loop only (trace already in memory). Output: results/real/climb_cost.txt

  python scripts/climb_cost.py
"""
import os
import subprocess

import numpy as np
import pandas as pd

R = "results/real"
BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")
FZ_GRID = ["--wide", "--alpha", "0.3", "--margin", "0"]
FZ_CLIMB = ["--climb", "--alpha", "1", "--margin", "0"]  # frozen for 5% on the study traces
VARIANTS = {"fixed": ["--static", "0.1", "2"], "grid (15 shadows)": FZ_GRID, "climber (5 shadows)": FZ_CLIMB}


def main():
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"))
    rates = rates[(rates.set == "new") & (rates["size"] == 0.05)].drop_duplicates("trace")
    picks = []
    for src in ["alibabaBlock", "cloudphysics", "tencentBlock"]:
        for _, r in rates[rates.source == src].sort_values("trace").head(2).iterrows():
            name = r.trace.split(":")[1]
            f = [x for x in os.listdir(os.path.join("data/new", src)) if x.split(".")[0] == name][0]
            picks.append((os.path.join("data/new", src, f), int(r.capacity)))
    res = {k: [] for k in VARIANTS}
    mem = {k: [] for k in VARIANTS}
    for p, cap in picks:
        for k, ex in VARIANTS.items():
            out = subprocess.run([BIN, "--trace", p, "--cap", str(cap), "--compat", "7"] + ex,
                                 capture_output=True, text=True, check=True).stdout
            d = dict(line.split(" ", 1) for line in out.splitlines())
            res[k].append(float(d["time_s"]) / int(d["req"]) * 1e9)
            mem[k].append(int(d["maxrss_kb"]) / 1024)
            print(p, k, f"{res[k][-1]:.0f} ns", flush=True)
    L = [f"S3-FIFO variants, 5% cache, {len(picks)} new traces, --compat 7: median ns per request | median peak MB"]
    for k in VARIANTS:
        L.append(f"  {k:<20} {np.median(res[k]):6.0f} ns | {np.median(mem[k]):.0f} MB")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "climb_cost.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
