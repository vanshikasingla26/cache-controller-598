"""Native controller (native/controller.c, libCacheSim in C): check against the Python results, measure its cost.

Part 1, 38 traces x 3 cache sizes, first 3M requests, 6 windows of 500k, margin rule on 5% shadows with each trace's
margin from sampled_rules_raw_r0.05 (the setting of online_controller.py):
  - the plan and the per-window hit rates must equal the Python online controller's (online_controller_f*.csv)
    wherever neither plan involves a randomized policy;
  - time: the controller against the live default cache alone (--plain), both in C with the requests in memory;
    the difference per request is the controller's cost (shadows, bookkeeping for carry, decisions, switches);
  - memory: peak resident set size of both runs, with libCacheSim's default hash tables (hashpower 24) and with
    tables sized to the cache (hashpower = ceil(log2(capacity)) + 1).
Part 2, the 21 traces with 12M requests, persistence rule on 5% shadows with the frozen settings
(frozen_rules.json): plan and hit rates against longer_traces_summary.csv / longer_traces_plans.csv, and time.

  bash native/build.sh && python -u scripts/native_bench.py --out results/real
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import paths  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "controller")
RAND = ("Cacheus", "LHD", "LeCaR")


def run(trace, cap, extra):
    cmd = [BIN, "--trace", trace, "--cap", str(cap)] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = {}
    for line in (p.stdout + p.stderr).splitlines():
        k, _, v = line.partition(" ")
        out[k] = v
    return {"plan": out["plan"], "hr": np.array([float(x) for x in out["hr"].split()]),
            "time_s": float(out["time_s"]), "req": int(out["req"]), "maxrss_mb": int(out["maxrss_kb"]) / 1024,
            "shadow_entries": int(out.get("shadow_entries", 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o, P = a.out, paths()
    rawp = os.path.join(o, "native_bench_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["part"], r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    # part 1
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        sr = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_f{fr}.csv")).set_index("trace")
        oc = pd.read_csv(os.path.join(o, f"online_controller_f{fr}.csv")).set_index("trace")
        for t in tune.index:
            if ("3M", t, round(float(fr), 4)) in done:
                continue
            cap = int(tune.loc[t, "capacity"])
            hp = max(10, math.ceil(math.log2(cap)) + 1)
            base = ["--window", "500000", "--nwin", "6"]
            ctl = base + ["--rule", "margin", "--margin", str(sr.loc[t, "margin_m"])]
            c24, p24 = run(P[t], cap, ctl), run(P[t], cap, base + ["--plain"])
            cs, ps = run(P[t], cap, ctl + ["--hashpower", str(hp)]), run(P[t], cap, base + ["--plain", "--hashpower", str(hp)])
            py = np.array([oc.loc[t, f"hr_w{w + 1}"] for w in range(6)])
            rnd = any(x in RAND for x in (c24["plan"] + ">" + oc.loc[t, "plan"]).split(">"))
            rows.append({"part": "3M", "trace": t, "size": float(fr), "capacity": cap, "hashpower_sized": hp,
                         "plan": c24["plan"], "plan_equals_python": c24["plan"] == oc.loc[t, "plan"],
                         "randomized": rnd, "max_abs_diff_python": float(np.max(np.abs(c24["hr"] - py))),
                         "sized_plan_equal": cs["plan"] == c24["plan"],
                         "sized_max_abs_diff": float(np.max(np.abs(cs["hr"] - c24["hr"]))),
                         "t_ctrl": c24["time_s"], "t_plain": p24["time_s"], "t_ctrl_sized": cs["time_s"],
                         "t_plain_sized": ps["time_s"], "rss_ctrl": c24["maxrss_mb"], "rss_plain": p24["maxrss_mb"],
                         "rss_ctrl_sized": cs["maxrss_mb"], "rss_plain_sized": ps["maxrss_mb"],
                         "shadow_entries": c24["shadow_entries"], "req": c24["req"]})
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  3M {t} {fr} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    # part 2
    fz = json.load(open(os.path.join(o, "frozen_rules.json")))
    raw = pd.read_csv(os.path.join(o, "longer_traces_raw.csv"))
    summ = pd.read_csv(os.path.join(o, "longer_traces_summary.csv"))
    raw = pd.read_csv(os.path.join(o, "longer_traces_raw.csv"))
    plans = pd.read_csv(os.path.join(o, "longer_traces_plans.csv"))
    for f in (0.01, 0.05, 0.1):
        g = summ[np.isclose(summ["size"], f) & (summ.est == "shadow5")].set_index("trace")
        for t in g.index:
            if ("12M", t, round(f, 4)) in done:
                continue
            cap = int(raw[(raw.trace == t) & np.isclose(raw["size"], f)].capacity.iloc[0])
            hp = max(10, math.ceil(math.log2(cap)) + 1)
            fr = fz["rules"][f"{f:g}_shadow5"]["persist"]
            # the summary's plan was chosen per held-out source; the native run uses the same settings so the
            # comparison checks the mechanics, and a second run uses the frozen settings
            base = ["--window", "500000", "--nwin", "24", "--hashpower", str(hp)]
            c = run(P[t], cap, base + ["--rule", "persist", "--smoother", fr["smoother"], "--param", str(fr["param"]),
                                       "--margin", str(fr["margin"])])
            pl = run(P[t], cap, base + ["--plain"])
            py_plan = g.loc[t, "persist_plan"]
            m = plans[(plans.trace == t) & np.isclose(plans["size"], f) & (plans.plan == c["plan"])]
            rows.append({"part": "12M", "trace": t, "size": f, "capacity": cap, "hashpower_sized": hp,
                         "plan": c["plan"], "plan_equals_python": c["plan"] == py_plan,
                         "randomized": any(x in RAND for x in (c["plan"] + ">" + py_plan).split(">")),
                         "max_abs_diff_python": float(np.max(np.abs(c["hr"] - m[[f"w{w + 1}" for w in range(24)]].values[0])))
                         if len(m) else np.nan,
                         "t_ctrl_sized": c["time_s"], "t_plain_sized": pl["time_s"], "rss_ctrl_sized": c["maxrss_mb"],
                         "rss_plain_sized": pl["maxrss_mb"], "shadow_entries": c["shadow_entries"], "req": c["req"],
                         **{f"hr_w{w + 1}": c["hr"][w] for w in range(24)}})
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  12M {t} {f} ({(time.time() - T0) / 60:.1f} min)", flush=True)

    # part 3: where the controller's time goes (38 traces, 5% cache, sized tables, no switches)
    tune = pd.read_csv(os.path.join(o, "s3fifo_tuning_raw_avg_f0.05.csv")).set_index("trace")
    for t in tune.index:
        if ("profile", t, 0.05) in done:
            continue
        cap = int(tune.loc[t, "capacity"])
        hp = ["--hashpower", str(max(10, math.ceil(math.log2(cap)) + 1)), "--window", "500000", "--nwin", "6"]
        nos = ["--rule", "margin", "--margin", "1000"]   # never switches
        r = {"part": "profile", "trace": t, "size": 0.05, "capacity": cap}
        for k, ex in (("plain", ["--plain"]), ("meta", nos + ["--profile-meta-only"]),
                      ("shadows", nos + ["--profile-shadows-only"]), ("full", nos)):
            x = run(P[t], cap, hp + ex)
            r[f"t_{k}"], r["req"] = x["time_s"], x["req"]
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)

    df = pd.DataFrame(rows)
    # an all-default plan is not in longer_traces_plans.csv: compare it with default S3-FIFO's continuous rates
    for i, r in df.iterrows():
        if r["part"] == "12M" and pd.isna(r["max_abs_diff_python"]) and set(r["plan"].split(">")) == {"S3FIFO(s=0.1,t=2)"}:
            x = raw[(raw.trace == r["trace"]) & np.isclose(raw["size"], r["size"])].iloc[0]
            ref = np.array([x[f"x_S3FIFO(s=0.1,t=2)_w{w + 1}"] for w in range(24)])
            df.loc[i, "max_abs_diff_python"] = float(np.max(np.abs(np.array([r[f"hr_w{w + 1}"] for w in range(24)]) - ref)))
    d3 = df[df.part == "3M"]
    det = d3[~d3.randomized.astype(bool)]
    ns = lambda tc, tp, r: ((tc - tp) / r * 1e9)  # noqa: E731
    L = ["NATIVE CONTROLLER (C, libCacheSim v0.3.5 as the Python bindings), requests held in memory, single thread.",
         f"Part 1: 38 traces x 3 sizes, 3M requests, margin rule on 5% shadows (setting of online_controller.py)",
         f"  plan equal to the Python controller: {int(d3.plan_equals_python.sum())}/{len(d3)}; deterministic plans with "
         f"hit rates equal to 1e-9: {int((det.max_abs_diff_python < 1e-9).sum())}/{len(det)}; with cache-sized hash "
         f"tables the plan is unchanged on {int(d3.sized_plan_equal.sum())}/{len(d3)}, max hit-rate change "
         f"{d3.sized_max_abs_diff.max():.1e}"]
    for fr in sorted(d3["size"].unique()):
        g = d3[d3["size"] == fr]
        L.append(f"  cache {fr:.0%}: live cache alone {np.median(g.t_plain_sized / g.req * 1e9):.0f} ns/request "
                 f"(median), controller adds {np.median(ns(g.t_ctrl_sized, g.t_plain_sized, g.req)):.0f} ns "
                 f"(median, IQR {np.percentile(ns(g.t_ctrl_sized, g.t_plain_sized, g.req), 25):.0f}-"
                 f"{np.percentile(ns(g.t_ctrl_sized, g.t_plain_sized, g.req), 75):.0f}); peak memory: live "
                 f"{np.median(g.rss_plain_sized):.0f} MB vs controller {np.median(g.rss_ctrl_sized):.0f} MB (median, sized "
                 f"tables), default tables {np.median(g.rss_plain):.0f} vs {np.median(g.rss_ctrl):.0f} MB; shadow entries "
                 f"/ cache capacity {np.median(g.shadow_entries / g.capacity):.2f}")
    d12 = df[df.part == "12M"]
    if len(d12):
        det12 = d12[~d12.randomized.astype(bool)]
        L.append(f"Part 2: 21 traces x 3 sizes, 12M requests, persistence rule on 5% shadows, frozen settings")
        L.append(f"  plan equal to the Python plan: {int(d12.plan_equals_python.sum())}/{len(d12)} (Python chose "
                 f"settings per held-out source; differences where they differ or a randomized policy is involved); "
                 f"deterministic matching plans with equal hit rates: "
                 f"{int(((det12.max_abs_diff_python < 1e-9) & det12.plan_equals_python).sum())}/"
                 f"{int(det12.plan_equals_python.sum())}")
        for fr in sorted(d12["size"].unique()):
            g = d12[d12["size"] == fr]
            L.append(f"  cache {fr:.0%}: controller adds {np.median(ns(g.t_ctrl_sized, g.t_plain_sized, g.req)):.0f} "
                     f"ns/request (median) over {np.median(g.t_plain_sized / g.req * 1e9):.0f} ns; memory "
                     f"{np.median(g.rss_plain_sized):.0f} -> {np.median(g.rss_ctrl_sized):.0f} MB (median)")
    dp = df[df.part == "profile"]
    if len(dp):
        q = lambda k: np.median((dp[f"t_{k}"] - dp.t_plain) / dp.req * 1e9)  # noqa: E731
        L.append(f"Part 3: where the time goes (38 traces, 5% cache, no switches), median ns/request over the live cache "
                 f"alone ({np.median(dp.t_plain / dp.req * 1e9):.0f} ns): bookkeeping for carry {q('meta'):.0f}, 17 "
                 f"shadows on the 5% sample {q('shadows'):.0f}, both {q('full'):.0f}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "native_bench.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
