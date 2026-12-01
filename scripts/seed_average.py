"""Average out the randomness of CACHEUS, LHD and LeCaR (final-report feedback).

libCacheSim's CACHEUS, LHD and LeCaR use random sampling and the Python binding exposes no seed, so two identical
runs give different hit rates. Every other candidate is deterministic. Here each of the three is run R times
(independent draws, per-request get(), unit-size objects, same capacity as s3fifo_tuning_raw_f{fr}.csv) and the
per-window hit rates are averaged. We then check whether anything built on the single-run rates changes:
  noise      per-window standard deviation across runs (hit-rate points)
  ceiling    best of 17 per window, minus default S3-FIFO, relative miss-ratio reduction vs ARC (Table 4 metric)
  wins       share of windows (2-6) where a randomized policy is the per-window winner
  persist    share of consecutive windows where last window's winner stays the best
  plans      reactive plans (settings and policies, margin 0) that change when the averaged rates are used

  python -u scripts/seed_average.py --fraction 0.1 --runs 5 --out results/real --tmp /tmp/seeds
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import POL, boot  # noqa: E402
from scripts.s3fifo_tuning import SETTINGS  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.window_sensitivity import reactive_plan  # noqa: E402

N, W, NWIN = 3_000_000, 500_000, 6
RAND = ["Cacheus", "LHD", "LeCaR"]


def window_rates(lcs, ids, cand, cap):
    R = lcs.Request
    c = getattr(lcs, cand)(cache_size=cap)
    h = np.fromiter((bool(c.get(R(obj_size=1, obj_id=o))) for o in ids), dtype=bool, count=len(ids))
    return h[:NWIN * W].reshape(NWIN, W).mean(axis=1)


def red(rates, arc):
    """relative miss-ratio reduction vs ARC over windows 2-6, in %"""
    m_arc = np.mean(1 - arc[1:])
    return (m_arc - np.mean(1 - np.asarray(rates)[1:])) / m_arc * 100


def persist(rates):
    H = np.array([[rates[c][w] for c in CANDS] for w in range(NWIN)])
    return np.mean([H[w + 1][H[w].argmax()] >= H[w + 1].max() - 1e-12 for w in range(NWIN - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tmp", default="/tmp/seeds")
    a = ap.parse_args()
    import libcachesim as lcs
    fr = f"{a.fraction:g}"
    os.makedirs(a.tmp, exist_ok=True)
    d = pd.read_csv(os.path.join(a.out, f"s3fifo_tuning_raw_f{fr}.csv"))
    P = paths()
    T0 = time.time()

    runs = {}  # trace -> cand -> (runs x windows)
    for r in d.itertuples():
        fn = os.path.join(a.tmp, f"{r.trace.replace(':', '_')}_f{fr}_r{a.runs}.npz")
        if not os.path.exists(fn):
            ids = read_records(P[r.trace], N)["id"].astype(np.uint64).tolist()
            z = {c: np.array([window_rates(lcs, ids, c, int(r.capacity)) for _ in range(a.runs)]) for c in RAND}
            np.savez(fn, **z)
            print(f"  {r.trace} ({(time.time() - T0) / 60:.1f} min)", flush=True)
        z = np.load(fn)
        runs[r.trace] = {c: z[c] for c in RAND}

    raw, out = [], []
    for _, r in d.iterrows():
        single = {c: np.array([r[f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS}
        avg = dict(single)
        for c in RAND:
            avg[c] = runs[r.trace][c].mean(axis=0)
            for w in range(NWIN):
                raw.append({"trace": r.trace, "source": r.source, "policy": c, "window": w + 1,
                            "single": single[c][w], "mean": avg[c][w],
                            "std": runs[r.trace][c][:, w].std(ddof=1)})
        o = {"trace": r.trace, "source": r.source}
        for k, rates in (("single", single), ("avg", avg)):
            ceil = [max(rates[c][w] for c in CANDS) for w in range(NWIN)]
            o[f"ceiling_{k}"] = red(ceil, rates["ARC"]) - red(rates[DEFAULT], rates["ARC"])
            o[f"wins_{k}"] = np.mean([max(CANDS, key=lambda c: rates[c][w]) in RAND for w in range(1, NWIN)])
            o[f"persist_{k}"] = persist(rates)
            o[f"plan_{k}"] = ">".join(reactive_plan(rates, CANDS, DEFAULT))
        o["plan_changed"] = o["plan_single"] != o["plan_avg"]
        o["plan_windows_changed"] = sum(x != y for x, y in zip(o["plan_single"].split(">"), o["plan_avg"].split(">")))
        out.append(o)
    raw, s = pd.DataFrame(raw), pd.DataFrame(out)
    raw.to_csv(os.path.join(a.out, f"seed_avg_raw_f{fr}.csv"), index=False)
    s.to_csv(os.path.join(a.out, f"seed_avg_summary_f{fr}.csv"), index=False)

    L = [f"RANDOMIZED POLICIES AVERAGED OVER {a.runs} RUNS, cache {a.fraction:.0%}, {len(s)} traces, windows 2-6"]
    for c in RAND:
        g = raw[(raw.policy == c) & (raw.window > 1)]
        L.append(f"  {c:<8} run-to-run std per window: mean {g['std'].mean() * 100:.3f} pts, "
                 f"max {g['std'].max() * 100:.3f} pts; single run minus mean: max abs "
                 f"{(g.single - g['mean']).abs().max() * 100:.3f} pts")
    for k, name in (("ceiling", "ceiling minus default S3-FIFO (%)"), ("wins", "windows won by a randomized policy"),
                    ("persist", "same winner in consecutive windows")):
        m1, lo1, hi1 = boot(s[f"{k}_single"].values)
        m2, lo2, hi2 = boot(s[f"{k}_avg"].values)
        fmt = (lambda x: f"{x:+.2f}") if k == "ceiling" else (lambda x: f"{x:.0%}")
        L.append(f"  {name}: single run {fmt(m1)} [{fmt(lo1)}, {fmt(hi1)}], averaged {fmt(m2)} [{fmt(lo2)}, {fmt(hi2)}]")
    L.append(f"  reactive plans (17 candidates, margin 0) that change with averaged rates: "
             f"{int(s.plan_changed.sum())}/{len(s)} traces, {int(s.plan_windows_changed.sum())}/{5 * len(s)} windows")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, f"seed_avg_summary_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
