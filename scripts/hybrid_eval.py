"""Hybrid controller (adaptive_s3fifo --hybrid) on the 92 new traces, with settings frozen beforehand, no new tuning.

  S3-FIFO in-place smoothing    from adaptive_s3fifo_frozen.json (tuned on the study traces)
  family switching              the persistence rule's frozen 5%-shadow settings (frozen_rules.json); the 1% setting
                                is a mean of the last 3 windows, which the hybrid approximates with EWMA weight 0.5
Compared, per trace, with static S3-FIFO and adaptive S3-FIFO (adaptive_s3fifo_test_raw.csv, same implementation)
and with switching whole policies (persistence rule, confirm_new_traces_raw_new_libmaster.csv). Gains over static
S3-FIFO in % of ARC's misses.

  python -u scripts/hybrid_eval.py --out results/real
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    fa = json.load(open(os.path.join(o, "adaptive_s3fifo_frozen.json")))
    fr = json.load(open(os.path.join(o, "frozen_rules.json")))["rules"]
    ad = pd.read_csv(os.path.join(o, "adaptive_s3fifo_test_raw.csv"))
    cf = pd.read_csv(os.path.join(o, "confirm_new_traces_raw_new_libmaster.csv"))
    rawp = os.path.join(o, "hybrid_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for _, r in cf.iterrows():
        f = r["size"]
        if (r.file, round(f, 4)) in done:
            continue
        p = fr[f"{f:g}_shadow5"]["persist"]
        palpha = p["param"] if p["smoother"] == "ewma" else 0.5
        cmd = [BIN, "--trace", r.file, "--cap", str(int(r.capacity)), "--window", "500000", "--nwin", str(int(r.nwin)),
               "--hybrid", "--alpha", str(fa[f"{f:g}"]["alpha"]), "--palpha", str(palpha), "--pmargin", str(p["margin"]),
               "--hashpower", str(max(10, int(np.ceil(np.log2(r.capacity))) + 1))]
        out = dict(line.split(" ", 1) for line in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines())
        hr = [float(x) for x in out["hr"].split()]
        rows.append({"trace": r.file, "size": f, "nwin": r.nwin, "plan": out["plan"],
                     "family_switches": int(out["family_switches"]), **{f"hybrid_w{w + 1}": v for w, v in enumerate(hr)}})
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {r.source}:{r.trace} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    hy = pd.DataFrame(rows)
    m = hy.merge(ad, on=["trace", "size"], suffixes=("", "_a")).merge(cf, left_on=["trace", "size"],
                                                                       right_on=["file", "size"], suffixes=("", "_c"))
    L = ["HYBRID CONTROLLER (in-place S3-FIFO tuning + persistent family switches), 92 new traces, fixed library, frozen "
         "settings. Gain over static S3-FIFO in % of ARC's misses, mean [95% CI] | better/worse | losses over 1%"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        res = {"hybrid": [], "adaptive": [], "switching": []}
        for _, r in g.iterrows():
            ws = range(1, int(r.nwin))
            arc = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
            st = np.mean([1 - r[f"static_w{w + 1}"] for w in ws])
            res["hybrid"].append((st - np.mean([1 - r[f"hybrid_w{w + 1}"] for w in ws])) / arc * 100)
            res["adaptive"].append((st - np.mean([1 - r[f"adaptive_w{w + 1}"] for w in ws])) / arc * 100)
            dm = np.mean([1 - r[f"default_w{w + 1}"] for w in ws])
            res["switching"].append((dm - np.mean([1 - r[f"persist_s5_w{w + 1}"] for w in ws])) / arc * 100)
        L.append(f"  cache {f:.0%} ({len(g)} traces; family switches per trace {g.family_switches.mean():.2f})")
        for k, v in res.items():
            v = np.array(v)
            mm, lo, hi = boot(v)
            L.append(f"    {k:<10} {mm:+.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())} | "
                     f"{int((v < -1).sum())}")
        for k in ("adaptive", "switching"):
            d = np.array(res["hybrid"]) - np.array(res[k])
            nz = d[np.abs(d) > 1e-9]
            L.append(f"    hybrid minus {k}: {d.mean():+.2f} ({int((nz > 0).sum())}/{int((nz < 0).sum())}, Wilcoxon p "
                     f"{wilcoxon(nz).pvalue if len(nz) >= 6 else float('nan'):.3f})")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(o, "hybrid.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
