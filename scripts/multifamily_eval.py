"""In-place tuning within a family plus rare family switches with carried-over contents (native/multifamily.c).

The live cache starts as S3-FIFO(0.1,2). 42 miniature shadows cover the tunable settings of S3-FIFO (15), 2Q (18) and
W-TinyLFU (9). Each window end the live cache moves in place to its family's best setting; it changes family only as
the switch rule allows. Switch rules tried (CONFIGS): never (= in-place S3-FIFO), commit once after window K, switch
when another family leads by a margin, or when the lead holds two windows in a row.

  tune: all rules on the study traces; per cache size the rule with the best mean gain is frozen
        (results/real/multifamily_frozen.json)
  test: all rules on the 92 new traces; the frozen rule is the reported result, the rest are shown for context
Gains over static S3-FIFO(0.1,2) (libCacheSim-compatible), % of ARC's misses, windows 2..n, with static and ARC taken
from the in-place S3-FIFO runs (adaptive_s3fifo_{tune,test}_raw_wide_lcs.csv).

  python -u scripts/multifamily_eval.py --phase tune [--shard i/n]
  python scripts/multifamily_eval.py --phase tune --summary
  python -u scripts/multifamily_eval.py --phase test [--shard i/n]
  python scripts/multifamily_eval.py --phase test --summary
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "multifamily")
R = "results/real"
CONFIGS = {"never": ["never"], "commit1": ["commit", "1"], "commit2": ["commit", "2"], "commit4": ["commit", "4"],
           "margin0.5": ["margin", "0.5"], "margin1": ["margin", "1"], "margin2": ["margin", "2"],
           "persist0.5": ["persist", "0.5"], "persist1": ["persist", "1"]}


def jobs(phase):
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"), usecols=["set", "trace", "size", "capacity"])
    if phase == "tune":
        base = pd.read_csv(os.path.join(R, "adaptive_s3fifo_tune_raw_wide_lcs.csv"))
        files = pd.read_csv(os.path.join(R, "confirm_new_traces_raw_libmaster.csv"))
        path = {f"{s}:{t}": f for s, t, f in files[["source", "trace", "file"]].values}
        rs = rates[rates.set == "study"]
        base["path"] = base.trace.map(path)
        base["key"] = base.trace
    else:
        base = pd.read_csv(os.path.join(R, "adaptive_s3fifo_test_raw_wide_lcs.csv"))
        rs = rates[rates.set == "new"]
        base["path"] = base.trace
        base["key"] = base.trace.map(lambda p: p.split("/")[2] + ":" + os.path.basename(p).split(".")[0])
    capm = {(t, round(f, 4)): int(c) for t, f, c in rs.drop_duplicates(["trace", "size"])[["trace", "size", "capacity"]].values}
    base["size"] = base["size"].round(4)
    base["cap"] = [capm.get((k, f), 0) for k, f in zip(base.key, base["size"])]
    return base[(base.cap > 0) & base.path.notna()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "test"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    base = jobs(a.phase)
    if not a.summary:
        si, sn = map(int, a.shard.split("/"))
        rawp = os.path.join(R, f"multifamily_{a.phase}_raw_{si}.csv")
        rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
        done = {(r["path"], round(r["size"], 4)) for r in rows}
        T0 = time.time()
        for p, f, cap, nw in base[["path", "size", "cap", "nwin"]].values.tolist()[si::sn]:
            if (p, round(f, 4)) in done:
                continue
            r = {"path": p, "size": f, "cap": int(cap), "nwin": int(nw)}
            for k, ex in CONFIGS.items():
                out = subprocess.run([BIN, "--trace", p, "--cap", str(int(cap)), "--nwin", str(int(nw)), "--switch"] + ex,
                                     capture_output=True, text=True, check=True).stdout
                d = dict(line.split(" ", 1) for line in out.splitlines())
                r.update({f"{k}_w{w + 1}": float(v) for w, v in enumerate(d["hr"].split())})
                r[f"{k}_plan"], r[f"{k}_switches"] = d["plan"], int(d["switches"])
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {p} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)
        return
    mf = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(R, f"multifamily_{a.phase}_raw_*.csv"))])
    mf["size"] = mf["size"].round(4)
    m = mf.merge(base[["path", "size"] + [c for c in base.columns if c.startswith(("static_w", "ARC_w"))]], on=["path", "size"])
    gains = {}
    for f in (0.01, 0.05, 0.1):
        g = m[np.isclose(m["size"], f)]
        for k in CONFIGS:
            v = []
            for _, r in g.iterrows():
                ws = range(1, int(r.nwin))
                miss = lambda q: np.mean([1 - r[f"{q}_w{w + 1}"] for w in ws])
                v.append((miss("static") - miss(k)) / miss("ARC") * 100)
            gains[(f, k)] = (np.array(v), g[f"{k}_switches"].mean())
    frozen_p = os.path.join(R, "multifamily_frozen.json")
    if a.phase == "tune":
        frozen = {str(f): max(CONFIGS, key=lambda k: gains[(f, k)][0].mean()) for f in (0.01, 0.05, 0.1)}
        json.dump(frozen, open(frozen_p, "w"), indent=1)
    frozen = json.load(open(frozen_p))
    L = [f"MULTI-FAMILY CONTROLLER, {a.phase} ({'study' if a.phase == 'tune' else 'new'} traces). Gain over static S3-FIFO, "
         "% of ARC's misses, windows 2..n: mean [95% CI] | better/worse | losses>1% | family switches per trace"]
    for f in (0.01, 0.05, 0.1):
        L.append(f"  cache {f:.0%} ({len(gains[(f, 'never')][0])} traces), frozen rule: {frozen[str(f)]}")
        for k in CONFIGS:
            v, sw = gains[(f, k)]
            b = boot(v)
            mark = " <- frozen" if k == frozen[str(f)] else ""
            L.append(f"    {k:<11} {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())} | "
                     f"{int((v < -1).sum())} | {sw:.2f}{mark}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, f"multifamily_{a.phase}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
