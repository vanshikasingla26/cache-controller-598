"""How often should in-place tuning decide? Adaptive S3-FIFO (wide grid, frozen smoothing) with decision windows of
125k, 250k, 500k (the default) and 1M requests, on the 92 new traces. Settings stay frozen (chosen for 500k).
To compare windows of different lengths over the same requests, every gain is computed over requests 1M to the end of
the replay (the first 1M requests are warm-up for all), with ARC's misses over the same requests from its 500k
windows. Gain over static S3-FIFO in % of ARC's misses.

  python -u scripts/adaptive_window.py --out results/real
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")
WINDOWS = (125000, 250000, 500000, 1000000)


def hr(p, cap, win, nwin, extra):
    out = subprocess.run([BIN, "--trace", p, "--cap", str(int(cap)), "--window", str(win), "--nwin", str(nwin)] + extra,
                         capture_output=True, text=True, check=True).stdout
    return np.array([float(x) for x in dict(line.split(" ", 1) for line in out.splitlines())["hr"].split()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    fz = json.load(open(os.path.join(o, "adaptive_s3fifo_frozen_wide.json")))
    cf = pd.read_csv(os.path.join(o, "confirm_new_traces_raw_new_libmaster.csv"))
    rawp = os.path.join(o, "adaptive_window_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for _, r in cf.iterrows():
        f = r["size"]
        if (r.file, round(f, 4)) in done:
            continue
        nreq = int(r.nwin) * 500000
        arc_m = np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(2, int(r.nwin))])   # requests 1M..end
        o_ = {"trace": r.file, "size": f, "arc_miss": arc_m}
        st = hr(r.file, r.capacity, 500000, int(r.nwin), ["--static", "0.1", "2"])
        o_["static_miss"] = float(np.mean(1 - st[2:]))
        for win in WINDOWS:
            nw = nreq // win
            ad = hr(r.file, r.capacity, win, nw, ["--wide", "--alpha", str(fz[f"{f:g}"]["alpha"]),
                                                  "--margin", str(fz[f"{f:g}"]["margin"])])
            skip = 1000000 // win
            o_[f"adaptive_{win}_miss"] = float(np.mean(1 - ad[skip:]))
        rows.append(o_)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {r.source}:{r.trace} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    d = pd.DataFrame(rows)
    L = ["IN-PLACE TUNING, DECISION WINDOW LENGTH (92 new traces, wide grid, settings frozen for 500k). Gain over static "
         "S3-FIFO over requests 1M..end, % of ARC's misses, mean [95% CI] | better/worse"]
    for f in (0.01, 0.05, 0.1):
        g = d[np.isclose(d["size"], f)]
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        for win in WINDOWS:
            v = ((g.static_miss - g[f"adaptive_{win}_miss"]) / g.arc_miss * 100).values
            m, lo, hi = boot(v)
            L.append(f"    window {win // 1000:>4}k  {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(o, "adaptive_window.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
