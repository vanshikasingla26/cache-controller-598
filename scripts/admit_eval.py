"""Admission control for S3-FIFO, tuned in place (native/admit_s3fifo.c).

On the 92 new traces at 1, 5 and 10% caches:
  filter    fixed admission filter: a first-time block is admitted only if seen again within 4 x cache IDs
  admit     in-place tuning over the 15 S3-FIFO settings x 4 admission settings (60 shadows), EWMA 0.3, margin 0
Compared with static S3-FIFO and with in-place S3-FIFO tuning without a filter (adaptive_s3fifo_test_raw_wide_lcs.csv),
in % of ARC's misses, windows 2..n.

  python -u scripts/admit_eval.py [--shard i/n]
  python scripts/admit_eval.py --summary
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

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "admit_s3fifo")
R = "results/real"
MODES = {"filter": ["--static", "0.1", "2", "0", "4"], "admit": ["--tune", "--grid", "admit"]}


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
        rawp = os.path.join(R, f"admit_raw_{si}.csv")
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
    wt = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(R, "admit_raw_*.csv"))])
    wt["size"] = wt["size"].round(4)
    m = wt.merge(base, on=["trace", "size"], suffixes=("", "_b"))
    L = ["ADMISSION CONTROL FOR S3-FIFO, new traces. % of ARC's misses, windows 2..n: mean [95% CI] | better/worse"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        res = {}
        for _, r in g.iterrows():
            ws = range(1, int(r.nwin))
            miss = lambda k: np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
            arc, s3 = miss("ARC"), miss("static")
            for k, v in [("fixed filter vs default S3-FIFO", (s3 - miss("filter")) / arc * 100),
                         ("tuned S3-FIFO + filter vs default", (s3 - miss("admit")) / arc * 100),
                         ("tuned S3-FIFO (no filter) vs default", (s3 - miss("adaptive")) / arc * 100),
                         ("tuned + filter vs tuned (no filter)", (miss("adaptive") - miss("admit")) / arc * 100)]:
                res.setdefault(k, []).append(v)
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        for k, v in res.items():
            v = np.array(v); b = boot(v)
            L.append(f"    {k:<38} {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
        pp = np.array([float(x.split(",")[2]) for p in g.admit_plan for x in p.split(">")[1:]])
        L.append(f"    filter switched on in {np.mean(pp < 1) * 100:.0f}% of decisions")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "admit.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
