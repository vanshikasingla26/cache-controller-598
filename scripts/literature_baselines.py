"""Policies from the literature and the offline optimum, against the controller, on the 92 new traces (fixed library).

Each runs alone in the native controller (--baseline): LIRS, 2Q, CLOCK-Pro, Hyperbolic, CAR, SLRU, QD-LP, S3-LRU,
and Belady (offline optimum, uses the trace's next-access times). Same replay as the confirmation (up to 12M
requests, 500k windows, 1/5/10% of unique blocks). Results are read together with confirm_new_traces_raw_new_libmaster
(default S3-FIFO, ARC, persistence rule) to report gains over default S3-FIFO in % of ARC's misses, and how much of the
gap from default S3-FIFO to Belady each closes.

  python -u scripts/literature_baselines.py --sizes 0.01,0.05 --out results/real
  python -u scripts/literature_baselines.py --ml --sizes 0.05 --subset 8 --out results/real   # GL-Cache, LRB, 3L-Cache
  python scripts/literature_baselines.py --summary --out results/real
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
from scripts.policy_selection_headroom import boot, name_of  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "controller_master")
NAMES = ["LIRS", "TwoQ", "ClockPro", "Hyperbolic", "CAR", "SLRU", "QDLP", "S3LRU", "Belady"]
# learned policies, from a build with XGBoost and LightGBM (bash native/build.sh ml); they work in bytes and on
# wall-clock training intervals, so the controller gives every block 4 KB and passes the trace's timestamps
ML = ["GLCache", "LRB", "ThreeLCache"]
BIN_ML = os.path.join(os.path.dirname(__file__), "..", "native", "controller_ml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="0.01,0.05,0.1")
    ap.add_argument("--summary", action="store_true", help="only write the summary")
    ap.add_argument("--ml", action="store_true", help="run the learned policies (separate raw file)")
    ap.add_argument("--subset", type=int, default=0,
                    help="only this many traces per large source, picked at random with seed 598 (the learned "
                         "policies take about 15 minutes per trace and size)")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    cf = pd.read_csv(os.path.join(a.out, "confirm_new_traces_raw_new_libmaster.csv"))
    rawp = os.path.join(a.out, "literature_baselines_ml_raw.csv" if a.ml else "literature_baselines_raw.csv")
    names, binary = (ML, BIN_ML) if a.ml else (NAMES, BIN)
    T0 = time.time()
    if not a.summary:
        keep = None
        if a.subset:
            files = cf.drop_duplicates("file")
            keep = set()
            for src, g in files.groupby("source"):
                if len(g) >= 10:
                    keep |= set(g.file.sample(n=a.subset, random_state=598))
        for f in [float(x) for x in a.sizes.split(",")]:
            for _, r in cf[np.isclose(cf["size"], f)].iterrows():
                if keep is not None and r.file not in keep:
                    continue
                rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
                if any(x["file"] == r.file and np.isclose(x["size"], f) for x in rows):
                    continue
                o = {"file": r.file, "source": r.source, "trace": r.trace, "size": f, "nwin": r.nwin, "capacity": r.capacity}
                hp = str(max(10, int(np.ceil(np.log2(r.capacity))) + 1))
                for b in names:
                    out = subprocess.run([binary, "--trace", r.file, "--cap", str(int(r.capacity)), "--window", "500000",
                                          "--nwin", str(int(r.nwin)), "--hashpower", hp, "--baseline", b],
                                         capture_output=True, text=True)
                    if out.returncode != 0:
                        continue
                    hr = [float(x) for x in out.stdout.splitlines()[0].split()[1:]]
                    o.update({f"{b}_w{w + 1}": v for w, v in enumerate(hr)})
                # re-read and append, so two processes (different sizes) can share the file
                rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
                rows.append(o)
                pd.DataFrame(rows).to_csv(rawp, index=False)
                print(f"  {r.source}:{r.trace} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    lb = pd.read_csv(os.path.join(a.out, "literature_baselines_raw.csv"))
    mlp = os.path.join(a.out, "literature_baselines_ml_raw.csv")
    if os.path.exists(mlp):
        ml = pd.read_csv(mlp)
        lb = lb.merge(ml[["file", "size"] + [c for c in ml.columns if c.split("_w")[0] in ML]], on=["file", "size"], how="left")
    m = lb.merge(cf, on=["file", "size"], suffixes=("", "_c"))
    L = ["LITERATURE POLICIES AND THE OFFLINE OPTIMUM ON THE 92 NEW TRACES (fixed library). Gain over default S3-FIFO in "
         "% of ARC's misses, mean [95% CI] | better/worse; and share of the default-to-Belady miss gap closed (median)"]
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        if not len(g):
            continue
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        for k in [x for x in NAMES if x != "ClockPro"] + ML + ["ARC", "persist_s5"]:
            v, gap = [], []
            for _, r in g.iterrows():
                ws = range(1, int(r.nwin))
                if f"{k}_w2" not in r or pd.isna(r[f"{k}_w2"]) or pd.isna(r["Belady_w2"]):
                    continue
                dm = np.mean([1 - r[f"default_w{w + 1}"] for w in ws])
                am = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
                km = np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
                bm = np.mean([1 - r[f"Belady_w{w + 1}"] for w in ws])
                v.append((dm - km) / am * 100)
                if dm - bm > 1e-9:
                    gap.append((dm - km) / (dm - bm) * 100)
            v = np.array(v)
            if not len(v):
                continue
            mm, lo, hi = boot(v)
            L.append(f"    {k:<11} {mm:+7.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())} | "
                     f"gap closed {np.median(gap):+.1f}%")
    # the learned policies ran on a subset (5% cache): compare on exactly those traces
    if os.path.exists(mlp):
        ad = pd.read_csv(os.path.join(a.out, "adaptive_s3fifo_test_raw.csv"))
        g = m[np.isclose(m["size"], 0.05) & m["LRB_w2"].notna()]
        g = g.merge(ad[np.isclose(ad["size"], 0.05)][["trace"] + [c for c in ad.columns if c.startswith(("static_w", "adaptive_w"))]],
                    left_on="file", right_on="trace", how="left", suffixes=("", "_ad"))
        wp = os.path.join(a.out, "adaptive_s3fifo_test_raw_wide.csv")
        if os.path.exists(wp):
            aw = pd.read_csv(wp)
            aw = aw[np.isclose(aw["size"], 0.05)][["trace"] + [c for c in aw.columns if c.startswith(("static_w", "adaptive_w"))]]
            aw.columns = ["trace"] + [c.replace("static_w", "staticwide_w").replace("adaptive_w", "adaptivewide_w") for c in aw.columns[1:]]
            g = g.merge(aw, left_on="file", right_on="trace", how="left", suffixes=("", "_aw"))
        L.append(f"  same {len(g)} traces as the learned policies (5% cache, 8 per large source picked with seed 598):")
        for k in ML + ["persist_s5", "adaptive"] + (["adaptivewide"] if "adaptivewide_w2" in g.columns else []):
            v = []
            for _, r in g.iterrows():
                ws = range(1, int(r.nwin))
                am = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
                base = {"adaptive": "static", "adaptivewide": "staticwide"}.get(k, "default")
                v.append((np.mean([1 - r[f"{base}_w{w + 1}"] for w in ws]) - np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])) / am * 100)
            v = np.array(v)
            mm, lo, hi = boot(v)
            L.append(f"    {k:<11} {mm:+7.2f}% [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
    L.append("  CLOCK-Pro is run but left out: libCacheSim's implementation gives hit rates far below LRU here (0.03 against "
             "0.18 on alibabaBlock_109 at 20k blocks), which points to a problem with it at unit object sizes, not to "
             "the policy")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "literature_baselines.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
