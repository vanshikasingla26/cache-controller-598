"""Does in-place tuning cost throughput when the cache is shared by many threads? native/blockcache_mt: one lock for the
cache metadata and the shadows, disk reads (O_DIRECT, 1 GB file) outside the lock. 4 of the 12 live-cache traces
(two Alibaba, one CloudPhysics, one Tencent), 5% cache, first 3M requests, 1 to 16 threads, fixed vs tuned, with the
shadows under the cache lock ("one"), under their own lock ("separate"), or batched per thread ("batched").
Output: results/real/blockcache_mt_raw.csv and blockcache_mt.txt

  python -u scripts/blockcache_mt_eval.py --backing /home/claude/backing.bin
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.blockcache_eval import picks_and_caps  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "blockcache_mt")
R = "results/real"
THREADS = [1, 2, 4, 8, 16]
SMODES = ["one", "separate", "batched"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backing", required=True)
    ap.add_argument("--nreq", type=int, default=3000000)
    a = ap.parse_args()
    picks, caps = picks_and_caps()
    picks = [picks[0], picks[1], picks[4], picks[8]]
    rawp = os.path.join(R, "blockcache_mt_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    for r in rows:
        if r["mode"] == "tuned" and not isinstance(r.get("smode"), str):
            r["smode"] = "one"  # rows from before the shadow modes existed
    done = {(r["trace"], int(r["threads"]), r["mode"], r.get("smode") if r["mode"] == "tuned" else "") for r in rows}
    for p in picks:
        for t in THREADS:
            for mode, sm in [("fixed", "")] + [("tuned", x) for x in SMODES]:
                if (p, t, mode, sm) in done:
                    continue
                cmd = [BIN, "--trace", p, "--cap", str(caps[p]), "--backing", a.backing, "--nreq", str(a.nreq),
                       "--threads", str(t)] + (["--tune", "--shadow-mode", sm] if mode == "tuned" else [])
                out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                d = dict(line.split(" ", 1) for line in out.splitlines())
                r = {"trace": p, "mode": mode, "smode": sm, **{k: (d[k] if k == "plan" else float(d[k])) for k in d}}
                rows.append(r)
                pd.DataFrame(rows).to_csv(rawp, index=False)
                print(f"  {os.path.basename(p)} t={t} {mode} {sm}: {r['req_per_s']:.0f} req/s hit {r['hit_ratio']:.4f} "
                      f"p99 {r['lat_p99_us']:.0f} us", flush=True)
    df = pd.DataFrame(rows)
    L = [f"MULTI-THREADED LIVE BLOCK CACHE ({df.trace.nunique()} traces, 5% cache, first {a.nreq // 1000000}M requests, disk "
         "reads outside the lock). Median over traces of req/s, and of tuned/fixed per trace."]
    L.append("  threads | fixed req/s | " + " | ".join(f"{m:>8} req/s  ratio" for m in SMODES) + " | hit fixed | hit tuned(sep)")
    for t in THREADS:
        f = df[(df.threads == t) & (df["mode"] == "fixed")].set_index("trace")
        parts = []
        for m in SMODES:
            u = df[(df.threads == t) & (df["mode"] == "tuned") & (df.smode == m)].set_index("trace")
            ks = [k for k in f.index if k in u.index]
            parts.append(f"{u.loc[ks].req_per_s.median():>14.0f} {(u.loc[ks].req_per_s / f.loc[ks].req_per_s).median():6.3f}" if ks else " " * 21)
        us = df[(df.threads == t) & (df["mode"] == "tuned") & (df.smode == "separate")]
        L.append(f"  {t:>7} | {f.req_per_s.median():>11.0f} | " + " | ".join(parts) +
                 f" | {f.hit_ratio.median():.4f} | {us.hit_ratio.median():.4f}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "blockcache_mt.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
