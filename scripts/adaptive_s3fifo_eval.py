"""In-place re-tuning of S3-FIFO (native/adaptive_s3fifo.c): tune on the study traces, freeze, test on new traces.

Both sides use the same S3-FIFO implementation (adaptive_s3fifo.c; within 0.03 hit-rate points of libCacheSim's on
spot checks): static S3-FIFO(s=0.1,t=2) is the baseline. The adaptive version re-tunes (s, t) in place from 5%
shadows of the 8 settings, smoothing with EWMA weight a and switching on a lead above a margin.
  --phase tune     38 study traces (up to 12M requests), grid a in {1, 0.3}, margin in {0, 0.5}; picks one setting
                   per cache size by mean gain and writes results/real/adaptive_s3fifo_frozen.json
  --phase test     the 92 new traces with the frozen setting
Gains over static S3-FIFO in % of ARC's misses (ARC from native_rates_master.csv for study traces and from
confirm_new_traces_raw_new_libmaster.csv for new ones), windows 2..n.

  python -u scripts/adaptive_s3fifo_eval.py --phase tune --out results/real
  python -u scripts/adaptive_s3fifo_eval.py --phase test --out results/real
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
from scripts.cost_aware_switcher import paths  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "adaptive_s3fifo")
WIN = 500000
GRID = [(1.0, 0.0), (1.0, 0.5), (0.3, 0.0), (0.3, 0.5)]  # --wide uses the same grid
SIZES = (0.01, 0.05, 0.1)


def run(p, cap, nwin, extra):
    out = subprocess.run([BIN, "--trace", p, "--cap", str(int(cap)), "--window", str(WIN), "--nwin", str(int(nwin))]
                         + extra, capture_output=True, text=True, check=True).stdout
    d = dict(line.split(" ", 1) for line in out.splitlines())
    return d["plan"], np.array([float(x) for x in d["hr"].split()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "test"], required=True)
    ap.add_argument("--wide", action="store_true", help="15 settings: s in {0.01,0.05,0.1,0.2,0.4} x t in {1,2,3}")
    ap.add_argument("--climb", action="store_true", help="hill climbing over continuous s and t in {1,2,3}, 5 shadows")
    ap.add_argument("--wider", action="store_true", help="32 settings: s in {0.005,...,0.6} x t in {1,2,3,4}")
    ap.add_argument("--on", default="new", choices=["new", "beyond", "cp_extra"],
                    help="test traces: the 92 new block traces, or the 26 key-value/CDN/photo traces")
    ap.add_argument("--rate", type=float, default=0.05, help="shadow sampling rate (sensitivity)")
    ap.add_argument("--window", type=int, default=500000, help="window length (sensitivity)")
    ap.add_argument("--compat", type=int, default=0,
                    help="S3_COMPAT bits passed to adaptive_s3fifo; 7 matches libCacheSim's S3-FIFO (outputs get _lcs)")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    sx = "_climb" if a.climb else "_wider" if a.wider else ("_wide" if a.wide else "")
    W = (["--climb"] if a.climb else ["--wider"] if a.wider else ["--wide"] if a.wide else []) + (["--rate", str(a.rate)] if a.rate != 0.05 else [])
    C = ["--compat", str(a.compat)] if a.compat else []
    cx = "_lcs" if a.compat else ""
    global WIN
    WIN = a.window
    tx = sx + ({"beyond": "_beyond", "cp_extra": "_cpextra"}.get(a.on, "")) + (f"_r{a.rate:g}" if a.rate != 0.05 else "") + \
        (f"_w{a.window // 1000}k" if a.window != 500000 else "") + cx
    if a.phase == "tune":
        nr = pd.read_csv(os.path.join(o, "native_rates_master.csv"))
        study = set(pd.read_csv(os.path.join(o, "s3fifo_tuning_raw_avg_f0.01.csv")).trace)
        nr = nr[nr.trace.isin(study)]
        P = paths()
        jobs = [(t, f, g.capacity.iloc[0], g.nwin.iloc[0], g.set_index("cand").loc["ARC"]) for (t, f), g in
                nr.groupby(["trace", "size"])]
        configs = [("static", ["--static", "0.1", "2"])] + [(f"a{al:g}_m{m:g}", ["--alpha", str(al), "--margin", str(m)] + W)
                                                            for al, m in GRID]
        rawp = os.path.join(o, f"adaptive_s3fifo_tune_raw{sx}{cx}.csv")
    else:
        fzp = os.path.join(o, f"adaptive_s3fifo_frozen{sx}{cx}.json")
        if not os.path.exists(fzp):
            fzp = os.path.join(o, f"adaptive_s3fifo_frozen{sx}.json")
        print("frozen settings from", fzp, flush=True)
        fz = json.load(open(fzp))
        if a.on == "cp_extra":   # ARC and capacities from the fixed-library rates of native_rates.py
            import glob
            from scripts.policy_selection_headroom import name_of
            files = {name_of(p_, "cp"): p_ for p_ in glob.glob("data/cp_extra/*.zst")}
            nr = pd.read_csv(os.path.join(o, "native_rates_master.csv"))
            nr = nr[nr.set == "cp_extra"]
            jobs = []
            for (t, f), g in nr.groupby(["trace", "size"]):
                arc = g.set_index("cand").loc["ARC"]
                jobs.append((files[t], f, g.capacity.iloc[0], g.nwin.iloc[0],
                             pd.Series({f"ARC_w{w + 1}": arc[f"w{w + 1}"] for w in range(int(g.nwin.iloc[0]))})))
        else:
            cf = pd.read_csv(os.path.join(o, "confirm_new_traces_raw_new_libmaster.csv" if a.on == "new"
                                          else "confirm_new_traces_raw_beyond_libmaster.csv"))
            jobs = [(r.file, r["size"], r.capacity, r.nwin, r) for _, r in cf.iterrows()]
        rawp = os.path.join(o, f"adaptive_s3fifo_test_raw{tx}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for t, f, cap, nwin, ref in jobs:
        if (t, round(f, 4)) in done:
            continue
        p = paths()[t] if a.phase == "tune" else t
        r = {"trace": t, "size": f, "nwin": nwin, **{f"ARC_w{w + 1}": ref[f"w{w + 1}" if a.phase == "tune" else f"ARC_w{w + 1}"]
                                                     for w in range(int(nwin))}}
        cfgs = configs if a.phase == "tune" else [
            ("static", ["--static", "0.1", "2"]),
            ("adaptive", ["--alpha", str(fz[f"{f:g}"]["alpha"]), "--margin", str(fz[f"{f:g}"]["margin"])] + W)]
        for name, ex in cfgs:
            plan, hr = run(p, cap, nwin, ex + C)
            r[f"{name}_plan"] = plan
            r.update({f"{name}_w{w + 1}": hr[w] for w in range(int(nwin))})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {t} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows)

    def gain(r, k):
        ws = range(1, int(r.nwin))
        s = np.mean([1 - r[f"static_w{w + 1}"] for w in ws])
        return (s - np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])) / np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws]) * 100

    L = [f"ADAPTIVE S3-FIFO ({a.phase} phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses"]
    frozen = {}
    names = [f"a{al:g}_m{m:g}" for al, m in GRID] if a.phase == "tune" else ["adaptive"]
    for f in SIZES:
        g = df[np.isclose(df["size"], f)]
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        best = None
        for k in names:
            v = np.array([gain(r, k) for _, r in g.iterrows()])
            m, lo, hi = boot(v)
            sw = np.mean([sum(x != y for x, y in zip(pl.split(">")[1:], pl.split(">")[:-1])) for pl in g[f"{k}_plan"]])
            L.append(f"    {k:<10} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | better/worse {int((v > 1e-9).sum())}/"
                     f"{int((v < -1e-9).sum())} | changes per trace {sw:.1f}")
            if best is None or m > best[1]:
                best = (k, m)
        if a.phase == "tune":
            al, mg = best[0][1:].split("_m")
            frozen[f"{f:g}"] = {"alpha": float(al), "margin": float(mg)}
    if a.phase == "tune":
        json.dump(frozen, open(os.path.join(o, f"adaptive_s3fifo_frozen{sx}{cx}.json"), "w"), indent=1)
        L.append(f"  frozen: {frozen}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(o, f"adaptive_s3fifo_{a.phase}{tx if a.phase == 'test' else sx + cx}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
