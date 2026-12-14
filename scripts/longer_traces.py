"""Longer traces (final report): does the picture change when the controller sees 12M requests instead of 3M?

The main study uses the first 3M requests (6 windows of 500k) of every trace. Workload changes on longer time
scales are not covered. Here the 21 traces with at least 12M requests (2 MSR, 10 CloudPhysics, 5 Alibaba, 4 Meta)
are replayed for 12M requests, 24 windows of 500k, with the same protocol:
  - cache sizes 1%, 5% and 10% of the unique blocks in the 12M requests;
  - exact per-window hit rates of the 17 candidates from continuous native runs (each window is its own trace file
    fed to the same cache object, which matches prefix differencing exactly); the randomized policies (CACHEUS,
    LHD, LeCaR) are the mean of 5 runs;
  - 5%-sampled shadow estimates computed the same way on the hash sample (miniature cache scaled by the rate,
    at least 50 blocks), as in the main study;
  - rules: the margin rule (our main rule), follow-the-winner (margin 0), re-tuning among the 8 S3-FIFO settings,
    the margin rule with history (history_rules.py: smoothed hit rates over past windows) and the history rule with
    regret backoff (backoff_rule.py), each deciding from
    exact rates or from the 5% shadows; the margin (and for the history rule the smoother) is chosen per held-out
    source on the other three sources, scored with exact rates minus the switching cost measured on the training
    sources in the main study;
  - plans are executed with carry mechanics, natively (exec_plan, checked equal to s3fifo_tuning.run_plan); a plan
    that uses a randomized policy is the mean of 5 executions.
Metric as in the main study: relative miss-ratio reduction vs ARC over windows 2-24, minus default S3-FIFO.
For comparison the summary also gives the main-study (3M) result on the same 21 traces.

  python -u scripts/longer_traces.py --out results/real --tmp /tmp/longer
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.s3fifo_tuning import W, make  # noqa: E402
W_MAIN = W
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.hybrid_selector import sample_mask  # noqa: E402
from scripts.margin_switcher import MARGINS  # noqa: E402
from scripts.s3fifo_tuning import SETTINGS  # noqa: E402
from scripts.history_rules import SMOOTHERS, smooth  # noqa: E402
from scripts.backoff_rule import backoff_plan  # noqa: E402
from scripts.persistence_rule import rho_est  # noqa: E402

N = 12_000_000
NW = N // W
SIZES = (0.01, 0.05, 0.1)
RAND = ("Cacheus", "LHD", "LeCaR")
RUNS = 5
RATE = 0.05
MIN_MINI = 50
OUTLIER = "msr:prxy_0"


def reader(lcs, fn):
    rp = lcs.ReaderInitParam(ignore_obj_size=True)
    return lcs.TraceReader(trace=fn, trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE, reader_init_params=rp)


def window_rates(lcs, files, cand, cap):
    c = make(lcs, cand, cap)
    out = []
    for fn in files:
        miss, _ = c.process_trace(reader(lcs, fn))
        out.append(1 - miss)
    return np.array(out)


def rates_all(lcs, files, cap):
    return {c: np.mean([window_rates(lcs, files, c, cap) for _ in range(RUNS if c in RAND else 1)], axis=0)
            for c in CANDS}


def exec_plan(lcs, files, wids, cap, plan):
    """carry mechanics as s3fifo_tuning.run_plan, with native window processing: at a switch, the old cache's
    resident blocks go into the new policy oldest first (by last access), and blocks accessed at least twice in
    the previous window get one extra access."""
    R = lcs.Request
    cur = plan[0]
    cache = make(lcs, cur, cap)
    seen_ids = np.zeros(0, dtype=np.uint64)
    seen_last = np.zeros(0, dtype=np.int64)
    hr = np.zeros(len(files))
    for w, fn in enumerate(files):
        if w > 0 and plan[w] != cur:
            new = make(lcs, plan[w], cap)
            # resident blocks: scan seen blocks from the most recent back and stop once all of the cache's
            # objects are found (same set as a full scan, far fewer lookups)
            n_obj, res = cache.get_n_obj(), []
            for i in np.argsort(-seen_last, kind="stable").tolist():
                if len(res) >= n_obj:
                    break
                if cache.find(R(obj_size=1, obj_id=int(seen_ids[i])), False) is not None:
                    res.append(i)
            order = np.array(res, dtype=np.int64)[np.argsort(seen_last[res], kind="stable")] if res else []
            prev = wids[w - 1]
            u, cnt = np.unique(prev, return_counts=True)
            hot = set(u[cnt >= 2].tolist())
            for i in order:
                o = int(seen_ids[i])
                new.insert(R(obj_size=1, obj_id=o))
                if o in hot:
                    new.get(R(obj_size=1, obj_id=o))
            cache, cur = new, plan[w]
        miss, _ = cache.process_trace(reader(lcs, fn))
        hr[w] = 1 - miss
        ids = wids[w]
        rev = ids[::-1]
        u, first_rev = np.unique(rev, return_index=True)          # last occurrence in this window
        last = w * W + (len(ids) - 1 - first_rev)
        allid = np.concatenate([seen_ids, u])
        alllast = np.concatenate([seen_last, last])
        o = np.lexsort((-alllast, allid))
        allid, alllast = allid[o], alllast[o]
        keep = np.ones(len(allid), bool)
        keep[1:] = allid[1:] != allid[:-1]
        seen_ids, seen_last = allid[keep], alllast[keep]
    return hr


def reactive(rates, cands, m=0.0, nw=None):
    nw = nw or NW
    plan = [DEFAULT]
    for w in range(1, nw):
        best = max(cands, key=lambda c: rates[c][w - 1])
        lead = (rates[best][w - 1] - rates[plan[-1]][w - 1]) * 100
        plan.append(best if lead > m else plan[-1])
    return plan


def history(rates, cands, kind, p, m, nw=None, persist=False):
    nw = nw or NW
    plan = [DEFAULT]
    for w in range(1, nw):
        sm = {c: smooth(rates[c], w, kind, p) for c in cands}
        best = max(cands, key=lambda c: sm[c])
        lead = (sm[best] - sm[plan[-1]]) * 100
        if persist:   # persistence_rule.py: weight the lead by the share of leads that lasted on this trace so far
            lead *= rho_est(rates, w)
        plan.append(best if lead > m else plan[-1])
    return plan


def main():
    global N, W, NW
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tmp", default="/tmp/longer")
    ap.add_argument("--rules", default="margin,follow,retune,history,backoff,persist",
                    help="rules to execute (margin is always run); others: follow, retune, history, backoff "
                         "(history rule plus regret backoff, backoff_rule.py; needs history), persist (persistence_rule.py)")
    ap.add_argument("--requests", type=int, default=N, help="requests replayed per trace")
    ap.add_argument("--window", type=int, default=W, help="window length in requests")
    ap.add_argument("--tag", default="", help="suffix for output files of a non-default run")
    ap.add_argument("--check", action="store_true", help="only check exec_plan against run_plan and exit")
    a = ap.parse_args()
    N, W = a.requests, a.window
    NW = N // W
    tg = a.tag
    RULES = ["margin"] + [r for r in a.rules.split(",") if r and r != "margin"]
    import libcachesim as lcs
    P = paths()
    os.makedirs(a.tmp, exist_ok=True)

    if a.check:
        from scripts.s3fifo_tuning import run_plan
        rec = read_records(P["msr:hm_0"], 6 * W)
        files, wids = [], []
        for w in range(6):
            fn = os.path.join(a.tmp, f"chk{w}.bin")
            rec[w * W:(w + 1) * W].tofile(fn)
            files.append(fn)
            wids.append(rec["id"][w * W:(w + 1) * W])
        for plan in ([DEFAULT, DEFAULT, "LRU", "LRU", "ARC", "ARC"], [DEFAULT, "WTinyLFU", "WTinyLFU", DEFAULT, "LRU", "LRU"]):
            x = exec_plan(lcs, files, wids, 8000, plan)
            y = run_plan(lcs, rec["id"].tolist(), 8000, plan)
            print(plan, np.round(x, 6), np.round(y, 6), "EQUAL" if np.allclose(x, y, atol=1e-9) else "DIFFERENT")
        return

    lens = pd.read_csv(os.path.join(a.out, "trace_lengths.csv")).set_index("trace")["requests"]
    traces = sorted(t for t in lens.index if lens[t] >= N)
    rawp = os.path.join(a.out, f"longer_traces_raw{tg}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], r["size"]) for r in rows}
    T0 = time.time()
    for t in traces:
        if all((t, f) in done for f in SIZES):
            continue
        rec = read_records(P[t], N)
        uniq = len(np.unique(rec["id"]))
        d = os.path.join(a.tmp, t.replace(":", "_"))
        os.makedirs(d, exist_ok=True)
        files, wids, sfiles = [], [], []
        mask = None
        for w in range(NW):
            fn = os.path.join(d, f"w{w}.bin")
            seg = rec[w * W:(w + 1) * W]
            seg.tofile(fn)
            files.append(fn)
            wids.append(seg["id"].copy())
        for f in SIZES:
            if (t, f) in done:
                continue
            cap = max(1, int(uniq * f))
            eff = max(RATE, min(1.0, MIN_MINI / cap))
            mask = sample_mask(rec["id"], eff)
            sfiles = []
            for w in range(NW):
                fn = os.path.join(d, f"s{w}.bin")
                rec[w * W:(w + 1) * W][mask[w * W:(w + 1) * W]].tofile(fn)
                sfiles.append(fn)
            exact = rates_all(lcs, files, cap)
            shadow = rates_all(lcs, sfiles, max(1, int(round(cap * eff))))
            r = {"trace": t, "size": f, "unique": uniq, "capacity": cap}
            for c in CANDS:
                r.update({f"x_{c}_w{w + 1}": exact[c][w] for w in range(NW)})
                r.update({f"s_{c}_w{w + 1}": shadow[c][w] for w in range(NW)})
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {t} {f:.0%}: rates done ({(time.time() - T0) / 60:.1f} min)", flush=True)
        shutil.rmtree(d)
    raw = pd.DataFrame(rows)

    # ---- rules, leave-one-source-out
    main_sw = {f: pd.read_csv(os.path.join(a.out, f"switching_raw_avg_f{f:g}.csv")).set_index("trace") for f in SIZES}

    def cost_of(f, ts):
        sw = main_sw[f]
        cs = []
        for t in ts:
            if t not in sw.index:
                continue
            plan = sw.loc[t, "plan"].split(">")
            cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
                   for w in range(1, 6) if plan[w] != plan[w - 1]]
        # the main study's cost is a loss of hit rate within one 500k window; the same number of extra misses
        # spread over a shorter window is a larger loss of that window's hit rate
        return max(0.0, float(np.mean(cs))) * 100 * W_MAIN / W

    planp = os.path.join(a.out, f"longer_traces_plans{tg}.csv")
    prow = pd.read_csv(planp).to_dict("records") if os.path.exists(planp) else []
    memo = {(p["trace"], p["size"], p["plan"]): np.array([p[f"w{w + 1}"] for w in range(NW)]) for p in prow}
    get = lambda r, k, c: np.array([r[f"{k}_{c}_w{w + 1}"] for w in range(NW)])  # noqa: E731
    out = []
    src = lambda t: t.split(":")[0]  # noqa: E731
    for f in SIZES:
        R = raw[raw["size"] == f].set_index("trace")
        for held in sorted({src(t) for t in R.index}):
            train = [t for t in R.index if src(t) != held]
            test = [t for t in R.index if src(t) == held]
            cost = cost_of(f, [t for t in main_sw[f].index if src(t) != held])
            for kind in ("x", "s"):
                sc = {m: np.mean([np.mean([get(R.loc[t], "x", p[w])[w] - cost / 100 * (p[w] != p[w - 1])
                                           for w in range(1, NW)])
                                  for t in train for p in [reactive({c: get(R.loc[t], kind, c) for c in CANDS},
                                                                    CANDS, m)]]) for m in MARGINS}
                mbest = max(MARGINS, key=lambda m: (sc[m], m))
                if "history" in RULES:
                    hs = {(k, q, m): np.mean([np.mean([get(R.loc[t], "x", p[w])[w] - cost / 100 * (p[w] != p[w - 1])
                                                       for w in range(1, NW)])
                                              for t in train for p in [history({c: get(R.loc[t], kind, c)
                                                                                for c in CANDS}, CANDS, k, q, m)]])
                          for k, q in SMOOTHERS for m in MARGINS}
                    hbest = max(hs, key=lambda x: (hs[x], x[2], -SMOOTHERS.index((x[0], x[1]))))
                if "persist" in RULES:
                    ps = {(k, q, m): np.mean([np.mean([get(R.loc[t], "x", p[w])[w] - cost / 100 * (p[w] != p[w - 1])
                                                       for w in range(1, NW)])
                                              for t in train for p in [history({c: get(R.loc[t], kind, c)
                                                                                for c in CANDS}, CANDS, k, q, m,
                                                                               persist=True)]])
                          for k, q in SMOOTHERS for m in MARGINS}
                    pbest = max(ps, key=lambda x: (ps[x], x[2]))
                for t in test:
                    rr = R.loc[t]
                    dec = {c: get(rr, kind, c) for c in CANDS}
                    xr = {c: get(rr, "x", c) for c in CANDS}
                    plans = {"margin": reactive(dec, CANDS, mbest)}
                    if "follow" in RULES:
                        plans["follow"] = reactive(dec, CANDS)
                    if "retune" in RULES:
                        plans["retune"] = reactive(dec, list(SETTINGS))
                    if "history" in RULES:
                        plans["history"] = history(dec, CANDS, *hbest)
                    if "persist" in RULES:
                        plans["persist"] = history(dec, CANDS, *pbest, persist=True)
                    m_arc = np.mean([1 - xr["ARC"][w] for w in range(1, NW)])
                    red = lambda hr: (m_arc - np.mean([1 - h for h in hr[1:]])) / m_arc * 100  # noqa: E731
                    base = red(xr[DEFAULT])
                    o = {"trace": t, "size": f, "est": "exact" if kind == "x" else "shadow5", "margin_m": mbest,
                         **({"history_rule": f"{hbest[0]}{hbest[1]:g} m{hbest[2]:g}"} if "history" in RULES else {}),
                         "ideal": red(np.array([max(xr[c][w] for c in CANDS) for w in range(NW)])) - base,
                         "winner_same": np.mean([max(CANDS, key=lambda c: xr[c][w]) == max(CANDS, key=lambda c: xr[c][w + 1])
                                             for w in range(NW - 1)])}
                    def run(p, k):
                        key = (t, f, ">".join(p))
                        if key not in memo:
                            if all(x == DEFAULT for x in p):
                                memo[key] = xr[DEFAULT]
                            else:
                                rec = read_records(P[t], N)
                                d = os.path.join(a.tmp, "plan")
                                os.makedirs(d, exist_ok=True)
                                files, wids = [], []
                                for w in range(NW):
                                    fn = os.path.join(d, f"w{w}.bin")
                                    rec[w * W:(w + 1) * W].tofile(fn)
                                    files.append(fn)
                                    wids.append(rec["id"][w * W:(w + 1) * W])
                                cap = int(rr["capacity"])
                                n = RUNS if any(x in RAND for x in p) else 1
                                memo[key] = np.mean([exec_plan(lcs, files, wids, cap, p) for _ in range(n)], axis=0)
                                prow.append({"trace": t, "size": f, "plan": key[2],
                                             **{f"w{w + 1}": memo[key][w] for w in range(NW)}})
                                pd.DataFrame(prow).to_csv(planp, index=False)
                                print(f"  executed {t} {f:.0%} {k} ({(time.time() - T0) / 60:.1f} min)", flush=True)
                        return memo[key]
                    if "backoff" in RULES:
                        plans["backoff"], o["backoff_regrets"], _ = backoff_plan(
                            dec, CANDS, hbest[0], hbest[1], hbest[2],
                            lambda pl, w: run(pl + [pl[-1]] * (NW - len(pl)), "backoff prefix")[w], nw=NW)
                    for k, p in plans.items():
                        key = (t, f, ">".join(p))
                        run(p, k)
                        o[k] = red(memo[key]) - base
                        o[f"{k}_switches"] = sum(p[w] != p[w - 1] for w in range(1, NW))
                        o[f"{k}_plan"] = ">".join(p)
                    out.append(o)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(a.out, f"longer_traces_summary{tg}.csv"), index=False)

    # ---- the same 21 traces in the main study (3M, exact and 5% shadows)
    L = [f"LONGER TRACES: {len(traces)} traces with >= {N / 1e6:g}M requests, {NW} windows of {W / 1e3:g}k, leave-one-source-out; "
         f"gain over default S3-FIFO in % of ARC's misses, windows 2-{NW}, mean [95% CI over traces]"]
    for f in SIZES:
        L.append(f"  cache {f:.0%}")
        g = df[(df["size"] == f) & (df.est == "exact")]
        m, lo, hi = boot(g.ideal.values)
        L.append(f"    best per window (ceiling) {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]; winner still best next window "
                 f"{g.winner_same.mean():.0%}")
        for est in ("exact", "shadow5"):
            g = df[(df["size"] == f) & (df.est == est)]
            for k in [r for r in RULES if r in g.columns]:
                m, lo, hi = boot(g[k].values)
                mo = g[g.trace != OUTLIER][k].mean()
                L.append(f"    {est:<7} {k:<7} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]  w/o {OUTLIER} {mo:+.2f}%  better "
                         f"{int((g[k] > 0).sum())}, worse {int((g[k] < 0).sum())}, switches {g[f'{k}_switches'].mean():.1f}")
        ms = pd.read_csv(os.path.join(a.out, f"margin_switcher_summary_avg_f{f:g}.csv"))
        ms = ms[ms.trace.isin(traces)]
        d3 = (ms.margin - ms.S3FIFO_default).values
        m, lo, hi = boot(d3)
        L.append(f"    main study (first 3M requests) on the same {len(ms)} traces: exact margin {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, f"longer_traces_summary{tg}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
