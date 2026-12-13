"""Closed-loop prototype: the controller running online, request by request, in front of a modelled SSD.

Everything before this ran offline: per-window hit rates were computed first, plans were chosen from them, and the
plans were executed afterwards. Here one loop does all of it as a deployed controller would:
  1. every request goes to the live cache (default S3-FIFO at the start);
  2. a request whose block ID falls in the 5% hash sample also goes to 17 miniature shadow caches (same sampling,
     scaling and 50-block floor as shadow_estimates in switcher_v2.py);
  3. at the end of each 500k-request window the controller reads the shadows' hit rates for that window, applies the
     margin rule (margin chosen on the other trace sources, from sampled_rules_raw_r0.05) and, if it switches, builds
     the new policy and carries the resident blocks over (oldest first, one extra access for blocks seen at least
     twice in the window), exactly as run_plan does.
Checks and measurements:
  plan check   the online plan must equal the offline plan in sampled_rules_raw_r0.05, and for plans without a
               randomized policy the online per-window hit rates must equal the offline execution
  CPU time     wall time of the loop with and without the shadow path (both in Python, so the ratio is the useful
               number; a native controller would cut both)
  latency      a device model: a hit is served from DRAM (HIT_US), a miss reads one 4 KB block from the SSD
               (MISS_US), plus the controller's own measured time per request. Mean latency and queue-depth-1
               throughput for default S3-FIFO alone and for the controller.
Outputs: online_controller_f{fr}.csv per trace, online_controller.txt.

  python -u scripts/online_controller.py --fraction 0.01 --out results/real
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, make  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.hybrid_selector import sample_mask  # noqa: E402
from scripts.switcher_v2 import MIN_MINI  # noqa: E402

RATE = 0.05
RAND = ("Cacheus", "LHD", "LeCaR")
HIT_US, MISS_US = 1.0, 100.0   # DRAM hit; NVMe 4 KB random read


def run_online(lcs, ids, cap, margin):
    """returns plan, per-window live hit rates, seconds with shadows"""
    R = lcs.Request
    arr = np.asarray(ids, dtype=np.uint64)
    rate = max(RATE, MIN_MINI / cap)
    sampled = sample_mask(arr, rate).tolist()
    c = max(MIN_MINI, int(round(cap * rate)))
    shadows = {k: make(lcs, k, c) for k in CANDS}
    cur, cache = DEFAULT, make(lcs, DEFAULT, cap)
    plan, hr = [DEFAULT], np.zeros(NWIN)
    last, prev_counts = {}, {}
    t0 = time.perf_counter()
    for w in range(NWIN):
        if w > 0:   # decision from the shadows' hit rates in window w-1
            best = max(CANDS, key=lambda k: sh_rate[k])
            nxt = best if (sh_rate[best] - sh_rate[cur]) * 100 > margin else cur
            if nxt != cur:
                new = make(lcs, nxt, cap)
                resident = [o for o in last if cache.find(R(obj_size=1, obj_id=o), False) is not None]
                resident.sort(key=last.get)
                for o in resident:
                    new.insert(R(obj_size=1, obj_id=o))
                    if prev_counts.get(o, 0) >= 2:
                        new.get(R(obj_size=1, obj_id=o))
                cache, cur = new, nxt
            plan.append(cur)
        h, counts, base = 0, {}, w * W
        sh_hits, n_s = dict.fromkeys(CANDS, 0), 0
        for t in range(base, base + W):
            o = ids[t]
            req = R(obj_size=1, obj_id=o)
            h += bool(cache.get(req))
            last[o] = t
            counts[o] = counts.get(o, 0) + 1
            if sampled[t]:
                n_s += 1
                for k, s in shadows.items():
                    sh_hits[k] += bool(s.get(R(obj_size=1, obj_id=o)))
        prev_counts = counts
        hr[w] = h / W
        sh_rate = {k: sh_hits[k] / max(n_s, 1) for k in CANDS}
    return plan, hr, time.perf_counter() - t0


def run_plain(lcs, ids, cap):
    R = lcs.Request
    cache = make(lcs, DEFAULT, cap)
    t0 = time.perf_counter()
    h = 0
    last, counts = {}, {}
    for t, o in enumerate(ids):   # same bookkeeping as the controller, without the shadows
        h += bool(cache.get(R(obj_size=1, obj_id=o)))
        last[o] = t
        counts[o] = counts.get(o, 0) + 1
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr, o = f"{a.fraction:g}", a.out
    tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    off = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_f{fr}.csv")).set_index("trace")
    P = paths()
    rawp = os.path.join(o, f"online_controller_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    T0 = time.time()
    for t in tune.index:
        if t in done:
            continue
        ids = read_records(P[t], W * NWIN)["id"].tolist()
        cap = int(tune.loc[t, "capacity"])
        plan, hr, sec = run_online(lcs, ids, cap, float(off.loc[t, "margin_m"]))
        sec_plain = run_plain(lcs, ids, cap)
        off_plan = off.loc[t, "margin_plan"]
        off_hr = np.array([off.loc[t, f"margin_w{w + 1}"] for w in range(NWIN)])
        rnd = any(p in RAND for p in plan)
        r = {"trace": t, "plan": ">".join(plan), "plan_matches_offline": ">".join(plan) == off_plan,
             "randomized": rnd, "max_abs_diff_vs_offline": float(np.max(np.abs(hr - off_hr))),
             "seconds_controller": sec, "seconds_plain": sec_plain}
        r.update({f"hr_w{w + 1}": hr[w] for w in range(NWIN)})
        r.update({f"default_w{w + 1}": tune.loc[t, f"cont_{DEFAULT}_w{w + 1}"] for w in range(NWIN)})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {t}: match {r['plan_matches_offline']}, diff {r['max_abs_diff_vs_offline']:.2e}, "
              f"{sec:.0f}s vs {sec_plain:.0f}s ({(time.time() - T0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows).set_index("trace")
    ws = [f"w{w + 1}" for w in range(1, NWIN)]
    miss_c = 1 - df[[f"hr_{w}" for w in ws]].mean(axis=1)
    miss_d = 1 - df[[f"default_{w}" for w in ws]].mean(axis=1)
    ctrl_us = (df.seconds_controller - df.seconds_plain).clip(lower=0) / (W * NWIN) * 1e6
    lat_d = HIT_US + miss_d * MISS_US
    lat_c = HIT_US + miss_c * MISS_US + ctrl_us
    det = ~df.randomized
    off_plans = off.reindex(df.index)["margin_plan"]
    mism = df.index[~df.plan_matches_offline]
    mism_rand = sum(any(p in RAND for p in (df.loc[t, "plan"] + ">" + off_plans[t]).split(">")) for t in mism)
    L = [f"ONLINE CONTROLLER, cache {a.fraction:.0%}, 5% shadows, margin rule (margin chosen on the other sources), "
         f"{len(df)} traces, windows 2-6",
         f"  online plan equals offline plan: {int(df.plan_matches_offline.sum())}/{len(df)}; deterministic plans "
         f"with identical per-window hit rates: {int((df.max_abs_diff_vs_offline[det] < 1e-12).sum())}/{int(det.sum())}"
         f" (randomized: {int((~det).sum())}, max diff {df.max_abs_diff_vs_offline[~det].max() if (~det).any() else 0:.4f}); "
         f"plans that differ and involve CACHEUS, LHD or LeCaR (whose shadows are random too): {mism_rand}/{len(mism)}",
         f"  Python loop time per request: plain {df.seconds_plain.sum() / (len(df) * W * NWIN) * 1e6:.2f} us, "
         f"with controller {df.seconds_controller.sum() / (len(df) * W * NWIN) * 1e6:.2f} us "
         f"(controller adds {ctrl_us.mean():.2f} us per request on average)",
         f"  device model: hit {HIT_US:g} us, miss {MISS_US:g} us (SSD 4 KB read)",
         f"  mean latency per request: default S3-FIFO {lat_d.mean():.2f} us, controller {lat_c.mean():.2f} us "
         f"(without the Python controller time {(lat_c - ctrl_us).mean():.2f} us)",
         f"  throughput at queue depth 1 (mean over traces): default {np.mean(1e6 / lat_d) / 1e3:.1f}k req/s, "
         f"controller {np.mean(1e6 / lat_c) / 1e3:.1f}k req/s, controller without its Python time "
         f"{np.mean(1e6 / (lat_c - ctrl_us)) / 1e3:.1f}k req/s",
         f"  traces where the controller (device time only) is faster/slower than default: "
         f"{int((miss_c < miss_d - 1e-12).sum())}/{int((miss_c > miss_d + 1e-12).sum())}; largest gain "
         f"{(lat_d - lat_c + ctrl_us).max():.2f} us ({(lat_d - lat_c + ctrl_us).idxmax()}), largest loss "
         f"{(lat_d - lat_c + ctrl_us).min():.2f} us ({(lat_d - lat_c + ctrl_us).idxmin()})"]
    txt = "\n".join(L)
    print(txt)
    sp = os.path.join(o, "online_controller.txt")
    old = open(sp).read().split("\n\n") if os.path.exists(sp) else []
    old = [b.strip() for b in old if b.strip() and f"cache {a.fraction:.0%}," not in b.split("\n")[0]]
    with open(sp, "w") as fh:
        fh.write("\n\n".join(old + [txt]) + "\n")


if __name__ == "__main__":
    main()
