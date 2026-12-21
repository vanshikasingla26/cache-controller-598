"""Is in-place tuning better than just picking a better fixed S3-FIFO setting?

Runs every one of the 15 (s, t) settings of the wide grid as a fixed S3-FIFO (adaptive_s3fifo --static) on the study
traces and on the 92 new traces. Reported on the new traces, gain over S3-FIFO(0.1,2) in % of ARC's misses:
  tuned once      the single setting with the best mean gain on the 38 study traces, used unchanged on the new ones
  best fixed      the best setting per trace in hindsight (not reachable)
  adaptive        in-place re-tuning, wide grid, frozen settings (adaptive_s3fifo_test_raw_wide.csv)

  python -u scripts/s3fifo_static_grid.py --set study --out results/real
  python -u scripts/s3fifo_static_grid.py --set new --out results/real
  python scripts/s3fifo_static_grid.py --summary --out results/real
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import paths  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")
GRID = [(s, t) for s in (0.01, 0.05, 0.1, 0.2, 0.4) for t in (1, 2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["study", "new"])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i (raw file gets _i)")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    if a.set:
        if a.set == "study":
            tr = pd.read_csv(os.path.join(o, "adaptive_s3fifo_tune_raw_wide.csv"))
            jobs = [(paths()[r.trace], r.trace, r["size"], r.nwin) for _, r in tr.iterrows()]
            caps = pd.read_csv(os.path.join(o, "native_rates_master.csv")).drop_duplicates(["trace", "size"]).set_index(["trace", "size"]).capacity
        else:
            tr = pd.read_csv(os.path.join(o, "confirm_new_traces_raw_new_libmaster.csv"))
            jobs = [(r.file, r.file, r["size"], r.nwin) for _, r in tr.iterrows()]
            caps = tr.set_index(["file", "size"]).capacity
        si, sn = map(int, a.shard.split("/"))
        jobs = jobs[si::sn]
        rawp = os.path.join(o, f"s3fifo_static_grid_{a.set}.csv" if sn == 1 else f"s3fifo_static_grid_{a.set}_{si}.csv")
        rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
        done = {(r["trace"], round(r["size"], 4)) for r in rows}
        T0 = time.time()
        for p, key, f, nw in jobs:
            if (key, round(f, 4)) in done:
                continue
            cap = int(caps.loc[(key, f)])
            r = {"trace": key, "size": f, "nwin": nw}
            out = subprocess.run([BIN, "--trace", p, "--cap", str(cap), "--window", "500000", "--nwin", str(int(nw)),
                                  "--static-wide"], capture_output=True, text=True, check=True).stdout  # all 15 in one pass
            d = dict(line.split(" ", 1) for line in out.splitlines())
            for s, t in GRID:
                hr = [float(x) for x in d[f"hr_{s:g},{t}"].split()]
                r.update({f"s{s:g}_t{t}_w{w + 1}": v for w, v in enumerate(hr)})
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {key} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    if a.summary:
        def load(name):
            parts = [os.path.join(o, x) for x in sorted(os.listdir(o)) if x.startswith(f"s3fifo_static_grid_{name}") and x.endswith(".csv")]
            return pd.concat([pd.read_csv(x) for x in parts]).drop_duplicates(["trace", "size"])
        st = load("study")
        nw_ = load("new")
        tune_s = pd.read_csv(os.path.join(o, "adaptive_s3fifo_tune_raw_wide.csv"))
        test = pd.read_csv(os.path.join(o, "adaptive_s3fifo_test_raw_wide.csv"))

        def g(r, arcsrc, k):
            ws = range(1, int(r.nwin))
            base = np.mean([1 - r[f"s0.1_t2_w{w + 1}"] for w in ws])
            arc = np.mean([1 - arcsrc[f"ARC_w{w + 1}"] for w in ws])
            return (base - np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])) / arc * 100

        L = ["FIXED S3-FIFO SETTINGS VS IN-PLACE TUNING (15-setting grid, own S3-FIFO). Gain over S3-FIFO(0.1,2) in % of "
             "ARC's misses, mean [95% CI] | better/worse"]
        for f in (0.01, 0.05, 0.1):
            ss = st[np.isclose(st["size"], f)].merge(tune_s[np.isclose(tune_s["size"], f)][["trace"] + [c for c in tune_s.columns if c.startswith("ARC_w")]], on="trace")
            mean_s = {f"s{s:g}_t{t}": np.mean([g(r, r, f"s{s:g}_t{t}") for _, r in ss.iterrows()]) for s, t in GRID}
            once = max(mean_s, key=mean_s.get)
            nn = nw_[np.isclose(nw_["size"], f)].merge(test[np.isclose(test["size"], f)], on=["trace", "size"], suffixes=("", "_t"))
            res = {f"tuned once ({once})": [], "best fixed (hindsight)": [], "adaptive (in place)": []}
            for _, r in nn.iterrows():
                res[f"tuned once ({once})"].append(g(r, r, once))
                res["best fixed (hindsight)"].append(max(g(r, r, f"s{s:g}_t{t}") for s, t in GRID))
                ws = range(1, int(r.nwin))
                arc = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
                res["adaptive (in place)"].append((np.mean([1 - r[f"static_w{w + 1}"] for w in ws])
                                                   - np.mean([1 - r[f"adaptive_w{w + 1}"] for w in ws])) / arc * 100)
            L.append(f"  cache {f:.0%} ({len(nn)} new traces; on the study traces {once} was best at {mean_s[once]:+.2f}%)")
            for k, v in res.items():
                v = np.array(v)
                m, lo, hi = boot(v)
                L.append(f"    {k:<28} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
        txt = "\n".join(L)
        print(txt)
        open(os.path.join(o, "s3fifo_static_grid.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
