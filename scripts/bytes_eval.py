"""In-place S3-FIFO tuning with real object sizes.

Caches are 1, 5 and 10% of the unique bytes in the replayed part (up to 12M requests). Per trace and size:
  static      our byte-size S3-FIFO, (s, t) = (0.1, 2)           native/s3fifo_bytes --static
  lib_s3fifo  libCacheSim's S3-FIFO, same setting (check)        native/lcs_bytes --policy S3FIFO
  ARC         libCacheSim's ARC (the normaliser)                  native/lcs_bytes --policy ARC
  adapt_req   in-place tuning, shadows compare request hit ratio (15-setting grid, EWMA 0.3, margin 0 as frozen
              for unit sizes; nothing tuned here)
  adapt_byte  the same with the shadows comparing byte hit ratio
Scores over windows 2..n: gain over static in % of ARC's misses, for request misses and for byte misses.

  python -u scripts/bytes_eval.py --set beyond [--shard i/n]
  python scripts/bytes_eval.py --summary --set beyond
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

N = os.path.join(os.path.dirname(__file__), "..", "native")
SIZES = (0.01, 0.05, 0.1)
WIN = 500000


def parse(out):
    d = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
    return [float(x) for x in d["hr"].split()], [float(x) for x in d["bhr"].split()], d.get("plan", "")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def traces(s):
    if s == "beyond":
        return sorted(glob.glob("data/beyond/*/*.zst"))
    if s == "more":
        return sorted(glob.glob("data/more/*/*.zst"))
    return sorted(glob.glob("data/new/*/*.zst"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="beyond", choices=["beyond", "new", "more"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    rawp = lambda i: os.path.join(a.out, f"bytes_eval_raw_{a.set}_{i}.csv")
    if not a.summary:
        si, sn = map(int, a.shard.split("/"))
        ts = traces(a.set)[si::sn]
        rows = pd.read_csv(rawp(si)).to_dict("records") if os.path.exists(rawp(si)) else []
        done = {(r["trace"], round(r["size"], 4)) for r in rows}
        T0 = time.time()
        for p in ts:
            if all((p, f) in done for f in SIZES):
                continue
            u = dict(line.split() for line in run([f"{N}/lcs_bytes", "--trace", p, "--unique"]).splitlines())
            nreq, ub = int(u["req"]), int(u["unique_bytes"])
            nwin = nreq // WIN
            if nwin < 4:
                continue
            for f in SIZES:
                if (p, f) in done:
                    continue
                cap = max(int(ub * f), 1)
                r = {"trace": p, "source": p.split("/")[2], "size": f, "nwin": nwin, "cap_bytes": cap,
                     "unique_objects": int(u["unique_objects"]), "unique_bytes": ub}
                base = ["--trace", p, "--cap", str(cap), "--nwin", str(nwin)]
                runs = {"static": [f"{N}/s3fifo_bytes"] + base + ["--static", "0.1", "2"],
                        "lib_s3fifo": [f"{N}/lcs_bytes"] + base + ["--policy", "S3FIFO"],
                        "ARC": [f"{N}/lcs_bytes"] + base + ["--policy", "ARC"],
                        "adapt_req": [f"{N}/s3fifo_bytes"] + base + ["--alpha", "0.3", "--margin", "0"],
                        "adapt_byte": [f"{N}/s3fifo_bytes"] + base + ["--alpha", "0.3", "--margin", "0", "--objective", "byte"]}
                for k, cmd in runs.items():
                    hr, bhr, plan = parse(run(cmd))
                    r.update({f"{k}_hr_w{w + 1}": v for w, v in enumerate(hr)})
                    r.update({f"{k}_bhr_w{w + 1}": v for w, v in enumerate(bhr)})
                    if plan:
                        r[f"{k}_plan"] = plan
                rows.append(r)
                pd.DataFrame(rows).to_csv(rawp(si), index=False)
                print(f"  {p} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
        return
    df = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(a.out, f"bytes_eval_raw_{a.set}_*.csv"))])

    def gain(r, k, m):
        ws = range(1, int(r.nwin))
        miss = lambda q: np.mean([1 - r[f"{q}_{m}_w{w + 1}"] for w in ws])
        return (miss("static") - miss(k)) / miss("ARC") * 100

    L = [f"REAL OBJECT SIZES, {a.set} traces: gain over our S3-FIFO(0.1,2) in % of ARC's misses (request misses | byte "
         "misses), windows 2..n, mean [95% CI] | better/worse"]
    for f in SIZES:
        g = df[np.isclose(df["size"], f)]
        if not len(g):
            continue
        chk = np.array([abs(np.mean([r[f"static_bhr_w{w + 1}"] - r[f"lib_s3fifo_bhr_w{w + 1}"] for w in range(1, int(r.nwin))]))
                        for _, r in g.iterrows()]) * 100
        L.append(f"  cache {f:.0%} of unique bytes ({len(g)} traces); our S3-FIFO vs libCacheSim byte hit ratio: "
                 f"median diff {np.median(chk):.3f}, max {chk.max():.3f} points")
        for k in ["ARC", "adapt_req", "adapt_byte"]:
            parts = []
            for m in ["hr", "bhr"]:
                v = np.array([gain(r, k, m) for _, r in g.iterrows()])
                mm, lo, hi = boot(v)
                parts.append(f"{mm:+.2f} [{lo:+.2f}, {hi:+.2f}] {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
            L.append(f"    {k:<11} request {parts[0]}  |  byte {parts[1]}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, f"bytes_eval_{a.set}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
