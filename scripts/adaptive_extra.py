"""More checks of in-place S3-FIFO tuning (wide grid, settings frozen in adaptive_s3fifo_frozen_wide.json).

  --variant beyond      the 26 key-value, CDN and photo traces (ARC from confirm_new_traces_raw_beyond_libmaster.csv)
  --variant rate0.01    the 92 new traces with 1% shadow sampling
  --variant rate0.1     ... 10% shadow sampling
  --variant w250k       ... 250k-request windows (same 12M requests)
  --variant w1m         ... 1M-request windows
Gain over static S3-FIFO(0.1,2) of the same implementation, in % of ARC's misses, windows 2..n.

  python -u scripts/adaptive_extra.py --variant beyond --out results/real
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
VARIANTS = {"beyond": ("_beyond_libmaster", 500000, 0.05), "rate0.01": ("_new_libmaster", 500000, 0.01),
            "rate0.1": ("_new_libmaster", 500000, 0.1), "w250k": ("_new_libmaster", 250000, 0.05),
            "w1m": ("_new_libmaster", 1000000, 0.05)}


def run(p, cap, W, nwin, extra):
    out = subprocess.run([BIN, "--trace", p, "--cap", str(int(cap)), "--window", str(W), "--nwin", str(int(nwin))] + extra,
                         capture_output=True, text=True, check=True).stdout
    d = dict(line.split(" ", 1) for line in out.splitlines())
    return d["plan"], np.array([float(x) for x in d["hr"].split()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    tag, W, rate = VARIANTS[a.variant]
    fz = json.load(open(os.path.join(o, "adaptive_s3fifo_frozen_wide.json")))
    cf = pd.read_csv(os.path.join(o, f"confirm_new_traces_raw{tag}.csv"))
    ws_arc = os.path.join(o, f"confirm_new_traces_raw_sens_{'w250k' if W == 250000 else 'w1m'}.csv") if W != 500000 else None
    arcsrc = pd.read_csv(ws_arc) if ws_arc and os.path.exists(ws_arc) else cf   # ARC at the same window length
    rawp = os.path.join(o, f"adaptive_extra_{a.variant}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for _, r in arcsrc.iterrows():
        f = r["size"]
        if (r.file, round(f, 4)) in done:
            continue
        nwin = int(r.nwin)
        o_ = {"trace": r.file, "source": r.source, "size": f, "nwin": nwin, **{f"ARC_w{w + 1}": r[f"ARC_w{w + 1}"] for w in range(nwin)}}
        for name, ex in (("static", ["--static", "0.1", "2"]),
                         ("adaptive", ["--wide", "--alpha", str(fz[f"{f:g}"]["alpha"]), "--margin", str(fz[f"{f:g}"]["margin"]),
                                       "--rate", str(rate)])):
            plan, hr = run(r.file, r.capacity, W, nwin, ex)
            o_[f"{name}_plan"] = plan
            o_.update({f"{name}_w{w + 1}": hr[w] for w in range(nwin)})
        rows.append(o_)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {r.source}:{r.trace} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows)
    L = [f"IN-PLACE S3-FIFO TUNING, variant {a.variant} (wide grid, frozen settings). Gain over static S3-FIFO(0.1,2), % "
         "of ARC's misses, mean [95% CI] | better/worse | losses over 1% | changes per trace"]
    for f in (0.01, 0.05, 0.1):
        g = df[np.isclose(df["size"], f)]
        v = np.array([(np.mean([1 - r[f"static_w{w + 1}"] for w in range(1, int(r.nwin))])
                       - np.mean([1 - r[f"adaptive_w{w + 1}"] for w in range(1, int(r.nwin))]))
                      / np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(1, int(r.nwin))]) * 100 for _, r in g.iterrows()])
        ch = np.mean([sum(x != y for x, y in zip(p.split(">")[1:], p.split(">")[:-1])) for p in g.adaptive_plan])
        m, lo, hi = boot(v)
        L.append(f"  cache {f:.0%} ({len(g)} traces): {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/"
                 f"{int((v < -1e-9).sum())} | {int((v < -1).sum())} | {ch:.1f}")
        if a.variant == "beyond":
            for src, gs in g.groupby("source"):
                vs = v[(g.source == src).values]
                L.append(f"      {src}: {vs.mean():+.2f}% over {len(vs)} traces")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(o, f"adaptive_extra_{a.variant}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
