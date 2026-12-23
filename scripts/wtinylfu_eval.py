"""In-place tuning on a second policy: W-TinyLFU's window size (native/adaptive_wtinylfu.c).

On the 92 new traces at 1, 5 and 10% caches (same capacities as everywhere else):
  fixed     window 1% of the cache (Caffeine's starting point)
  shadows   in-place tuning from 9 miniature shadows (windows 0.5% to 80%), EWMA 0.3, margin 0 (the settings frozen
            for S3-FIFO; nothing tuned here)
  climb     Caffeine's hill climber on the live cache
Gains over fixed W-TinyLFU and over default S3-FIFO (our libCacheSim-compatible version, from
adaptive_s3fifo_test_raw_wide_lcs.csv), in % of ARC's misses, windows 2..n.

  python -u scripts/wtinylfu_eval.py [--shard i/n]
  python scripts/wtinylfu_eval.py --summary
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_wtinylfu")
R = "results/real"
MODES = {"fixed": ["--static", "0.01"], "shadows": ["--shadows"], "climb": ["--climb"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    base = pd.read_csv(os.path.join(R, "adaptive_s3fifo_test_raw_wide_lcs.csv"))
    base["size"] = base["size"].round(4)
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"), usecols=["set", "trace", "size", "capacity"])
    rates = rates[rates.set == "new"].drop_duplicates(["trace", "size"])
    capm = {(t, round(f, 4)): int(c) for t, f, c in rates[["trace", "size", "capacity"]].values}
    base["cap"] = [capm.get((p.split("/")[2] + ":" + os.path.basename(p).split(".")[0], f), 0)
                   for p, f in zip(base.trace, base["size"])]
    base = base[base.cap > 0]
    if not a.summary:
        si, sn = map(int, a.shard.split("/"))
        jobs = base[["trace", "size", "cap", "nwin"]].values.tolist()[si::sn]
        rawp = os.path.join(R, f"wtinylfu_raw_{si}.csv")
        rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
        done = {(r["trace"], round(r["size"], 4)) for r in rows}
        T0 = time.time()
        for p, f, cap, nw in jobs:
            if (p, round(f, 4)) in done:
                continue
            r = {"trace": p, "size": f, "cap": int(cap), "nwin": int(nw)}
            for k, ex in MODES.items():
                out = subprocess.run([BIN, "--trace", p, "--cap", str(int(cap)), "--nwin", str(int(nw))] + ex,
                                     capture_output=True, text=True, check=True).stdout
                d = dict(line.split(" ", 1) for line in out.splitlines())
                r.update({f"{k}_w{w + 1}": float(v) for w, v in enumerate(d["hr"].split())})
                r[f"{k}_plan"] = d["plan"]
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {p} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
        return
    wt = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(R, "wtinylfu_raw_*.csv"))])
    wt["size"] = wt["size"].round(4)
    m = wt.merge(base, on=["trace", "size"], suffixes=("", "_b"))
    L = ["IN-PLACE TUNING OF W-TINYLFU'S WINDOW, new traces. % of ARC's misses, windows 2..n: mean [95% CI] | better/worse"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        res = {}
        for _, r in g.iterrows():
            ws = range(1, int(r.nwin))
            miss = lambda k: np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
            arc, wfix, s3 = miss("ARC"), miss("fixed"), miss("static")
            for k, v in [("shadows vs fixed W-TinyLFU", (wfix - miss("shadows")) / arc * 100),
                         ("climb vs fixed W-TinyLFU", (wfix - miss("climb")) / arc * 100),
                         ("fixed W-TinyLFU vs default S3-FIFO", (s3 - wfix) / arc * 100),
                         ("shadows W-TinyLFU vs default S3-FIFO", (s3 - miss("shadows")) / arc * 100),
                         ("in-place S3-FIFO vs default S3-FIFO", (s3 - miss("adaptive")) / arc * 100)]:
                res.setdefault(k, []).append(v)
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        for k, v in res.items():
            v = np.array(v); b = boot(v)
            L.append(f"    {k:<38} {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
        wins = [float(x) for p in g.shadows_plan for x in p.split(">")[1:]]
        L.append(f"    windows chosen by the shadows: median {np.median(wins):.3g}, at 1% or less in "
                 f"{np.mean(np.array(wins) <= 0.01) * 100:.0f}% of decisions, at 20% or more in {np.mean(np.array(wins) >= 0.2) * 100:.0f}%")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "wtinylfu.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
