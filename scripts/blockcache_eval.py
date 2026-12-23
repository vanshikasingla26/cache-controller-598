"""In-place tuning on a live data path: native/blockcache (4 KB buffers in memory, misses read from a 1 GB file with
O_DIRECT). 12 new traces picked with seed 598 (4 each from Alibaba, CloudPhysics and Tencent), 5% cache, first N
requests, fixed S3-FIFO(0.1,2) vs in-place tuning, run alternately on an otherwise idle machine, single thread.
Output: results/real/blockcache_raw_<N>M.csv and blockcache_<N>M.txt

  dd if=/dev/urandom of=/home/claude/backing.bin bs=1M count=1024
  python -u scripts/blockcache_eval.py --backing /home/claude/backing.bin --nreq 12000000
"""
import argparse
import os
import random
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "blockcache")
R = "results/real"


def picks_and_caps():
    c = pd.read_csv(os.path.join(R, "confirm_new_traces_raw_new_libmaster.csv"))
    c = c[np.isclose(c["size"], 0.05)]
    rng = random.Random(598)
    picks = []
    for src in ["alibabaBlock", "cloudphysics", "tencentBlock"]:
        picks += rng.sample(sorted(c[c.source == src].file), 4)
    return picks, {p: int(c[c.file == p].capacity.iloc[0]) for p in picks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backing", required=True)
    ap.add_argument("--nreq", type=int, default=3000000)
    a = ap.parse_args()
    picks, caps = picks_and_caps()
    rawp = os.path.join(R, f"blockcache_raw_{a.nreq // 1000000}M.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], r["mode"]) for r in rows}
    for p in picks:
        for mode in ["fixed", "tuned"]:
            if (p, mode) in done:
                continue
            cmd = [BIN, "--trace", p, "--cap", str(caps[p]), "--backing", a.backing, "--nreq", str(a.nreq)] + \
                  (["--tune"] if mode == "tuned" else [])
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            d = dict(line.split(" ", 1) for line in out.splitlines())
            r = {"trace": p, "mode": mode, "cap": caps[p], **{k: (d[k] if k == "plan" else float(d[k])) for k in d}}
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {p} {mode}: hit {r['hit_ratio']:.4f} reads {r['disk_reads']:.0f} {r['req_per_s']:.0f} req/s "
                  f"p50 {r['lat_p50_us']:.1f} p99 {r['lat_p99_us']:.1f} us shadow {r['shadow_ns_per_req']:.0f} ns", flush=True)
    df = pd.DataFrame(rows)
    f, t = df[df["mode"] == "fixed"].set_index("trace"), df[df["mode"] == "tuned"].set_index("trace")
    ks = [k for k in f.index if k in t.index]
    f, t = f.loc[ks], t.loc[ks]
    red = (f.disk_reads - t.disk_reads) / f.disk_reads * 100
    thr = (t.req_per_s - f.req_per_s) / f.req_per_s * 100
    L = [f"LIVE BLOCK CACHE ({len(ks)} new traces, 5% cache, first {a.nreq // 1000000}M requests, 4 KB blocks, O_DIRECT "
         "reads from a 1 GB file). Tuned in place vs fixed S3-FIFO(0.1,2): mean [95% CI] | tuned better/worse"]
    for name, v, sign in [("disk reads saved (%)", red, 1), ("throughput change (%)", thr, 1),
                          ("hit ratio change (points)", (t.hit_ratio - f.hit_ratio) * 100, 1),
                          ("p50 latency change (us)", t.lat_p50_us - f.lat_p50_us, -1),
                          ("p99 latency change (us)", t.lat_p99_us - f.lat_p99_us, -1)]:
        m, lo, hi = boot(np.array(v))
        L.append(f"  {name:<28} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {int((sign * v > 0).sum())}/{int((sign * v < 0).sum())}")
    L.append(f"  time in shadows and decisions: median {t.shadow_ns_per_req.median():.0f} ns per request; "
             f"fixed cache median {f.req_per_s.median():.0f} req/s, p50 {f.lat_p50_us.median():.1f} us")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, f"blockcache_{a.nreq // 1000000}M.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
