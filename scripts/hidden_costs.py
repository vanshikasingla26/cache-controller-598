"""Hidden costs of the controller and of our experiments (final report): memory, training and inference time,
and the compute the evaluation needed. Complements shadow_overhead17.py, which measured time per request.

1. Memory. Shadows keep metadata only (block IDs and policy state), never the data blocks. Per-entry metadata is
   measured for every policy as the slope of peak resident memory (VmHWM, fresh process) between libCacheSim caches
   filled with 200k and 800k unique blocks; the slope cancels fixed and preallocated parts (small caches are
   dominated by preallocated hash tables, so measuring them directly is meaningless). Shadow memory for every
   trace and size = sum over the 17 candidates of entries x bytes per entry (miniature capacity = rate x capacity,
   at least 50 blocks), reported against the cached data (4 KB blocks) and the live cache's own metadata.
   Some policies also show a large fixed allocation. It is libCacheSim's default hash table (2^24 buckets per cache
   object); a check compares a 20k-entry cache with the default and with a table sized to the cache (2^16).
2. Training and inference. The learned switcher (6 experts, one regressor each, ridge or 150-tree GBR picked by
   leave-one-trace-out CV) and the switch-or-stay classifier (logistic regression) are fit on matrices with the
   shapes of one leave-one-source-out fold at a 1% cache (rows from 28-34 training traces x 5 windows; 26 workload
   features plus expert gains). Values are drawn at random; fitting time depends on shape, not values. Reported:
   time to fit one fold (including the model-selection CV) and time per decision (one prediction).
3. Experiment compute. Native time to simulate one candidate on one trace (per request, from the timing runs
   above) and the time of one carry-mechanics plan execution in Python (run_plan), from which the CPU time of the
   main evaluation is estimated (exact rates of 17 candidates x 38 traces x 3 sizes, randomized policies 5 times,
   plus plan executions).

  python scripts/hidden_costs.py --out results/real
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, paths  # noqa: E402
from scripts.hybrid_selector import sample_mask  # noqa: E402
from scripts.shadow_overhead import TRACES  # noqa: E402

MIN_MINI = 50
RAND = ("Cacheus", "LHD", "LeCaR")

CHILD = r"""
import sys, json, time
sys.path.insert(0, {root!r})
import libcachesim as lcs
from scripts.shadow_overhead import make
def rss():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS'): return int(l.split()[1])
def hwm():
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM'): return int(l.split()[1])
jobs = json.loads(sys.argv[1])
rp = lcs.ReaderInitParam(ignore_obj_size=True)
rd = lcs.TraceReader(trace=jobs[0][0], trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE, reader_init_params=rp)
base = rss()
caches = []
t = time.perf_counter()
for fn, cand, cap in jobs:
    rd = lcs.TraceReader(trace=fn, trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE, reader_init_params=rp)
    c = make(lcs, cand, cap)
    c.process_trace(rd)
    caches.append(c)
print(json.dumps({{"kb": hwm() - base, "s": time.perf_counter() - t}}))
"""


def _child(jobs):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out = subprocess.run([sys.executable, "-c", CHILD.format(root=root), json.dumps(jobs)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def child_kb(jobs):
    """memory of the caches alone: the same run with every capacity set to 100 blocks is subtracted, which removes the
    trace reader's buffers and the per-process overhead of each cache object"""
    full = _child(jobs)
    tiny = _child([[fn, cand, 100] for fn, cand, _ in jobs])
    return {"kb": max(0, full["kb"] - tiny["kb"]), "s": full["s"]}


def bytes_per_entry(tmp):
    """Per-entry metadata of each policy in libCacheSim: peak resident memory of a cache filled with 800k unique
    blocks minus one filled with 200k, divided by 600k. The slope cancels fixed and preallocated parts."""
    n = 1_200_000
    rec = np.zeros(n, dtype=[("t", "<u4"), ("id", "<u8"), ("size", "<u4"), ("nxt", "<i8")])
    rec["id"] = np.arange(1, n + 1)
    rec["size"] = 4096
    rec["nxt"] = -1
    fn = os.path.join(tmp, "uniq.bin")
    rec.tofile(fn)
    out, fixed = {}, {}
    base = _child([[fn, "LRU", 100]])["kb"]
    for cand in CANDS:
        a = _child([[fn, cand, 200_000]])["kb"]
        b = _child([[fn, cand, 800_000]])["kb"]
        out[cand] = max(0.0, (b - a) * 1024 / 600_000)
        fixed[cand] = max(0.0, (a * 1024 - out[cand] * 200_000 - base * 1024) / 2 ** 20)   # MB beyond a tiny LRU
        print(f"  {cand}: {out[cand]:.0f} bytes/entry, fixed {fixed[cand]:.1f} MB", flush=True)
    return out, fixed


def memory(out):
    """shadow metadata relative to the live cache, from entry counts and measured bytes per entry"""
    P, rows = paths(), []
    with tempfile.TemporaryDirectory() as tmp:
        bpe, fixed = bytes_per_entry(tmp)
        hp = hashpower_check(tmp)
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(out, f"s3fifo_tuning_raw_f{fr}.csv")).set_index("trace")
        for t in tune.index:
            cap = int(tune.loc[t, "capacity"])
            r = {"fraction": float(fr), "trace": t, "capacity": cap}
            for rate in (0.01, 0.05):
                c = max(1, int(round(cap * max(rate, min(1.0, MIN_MINI / cap)))))
                r[f"shadow{rate:g}_17_bytes"] = sum(bpe[x] * c for x in CANDS)
                r[f"shadow{rate:g}_entries_ratio"] = 17 * c / cap
            r["data_bytes_4k"] = cap * 4096
            r["live_meta_bytes"] = cap * bpe[DEFAULT]
            rows.append(r)
    return pd.DataFrame(rows), bpe, fixed, hp


HP_CHILD = r"""
import libcachesim as lcs, sys
def hwm():
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM'): return int(l.split()[1])
rp = lcs.ReaderInitParam(ignore_obj_size=True)
rd = lcs.TraceReader(trace=sys.argv[3], trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE, reader_init_params=rp)
b = hwm()
c = getattr(lcs, sys.argv[1])(cache_size=20000, hashpower=int(sys.argv[2]))
c.process_trace(rd)
print((hwm() - b) / 1024)
"""


def hashpower_check(tmp):
    """libCacheSim gives every cache a hash table of 2^24 buckets by default. Peak memory of a 20k-entry cache after
    200k unique inserts, with the default and with a table sized to the cache (2^16)."""
    n = 200_000
    rec = np.zeros(n, dtype=[("t", "<u4"), ("id", "<u8"), ("size", "<u4"), ("nxt", "<i8")])
    rec["id"] = np.arange(1, n + 1)
    rec["size"] = 4096
    rec["nxt"] = -1
    fn = os.path.join(tmp, "hp.bin")
    rec.tofile(fn)
    out = {}
    for cand in ("LRU", "S3FIFO", "LeCaR", "Cacheus", "WTinyLFU"):
        out[cand] = [float(subprocess.run([sys.executable, "-c", HP_CHILD, cand, str(hp), fn], capture_output=True,
                                          text=True, check=True).stdout.strip()) for hp in (24, 16)]
        print(f"  {cand}: hashpower 24 {out[cand][0]:.0f} MB, hashpower 16 {out[cand][1]:.0f} MB", flush=True)
    return out


def training():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scripts.learned_selector import make_models
    rng = np.random.default_rng(0)
    res = {}
    # learned switcher, one fold: ~30 training traces x 5 windows, 6 expert gains + 26 features, 6 targets
    ntr, k, nf = 30, 6, 26
    X = rng.normal(size=(ntr * 5, k + nf))
    Y = rng.normal(size=(ntr * 5, k))
    groups = np.repeat(np.arange(ntr), 5)
    t = time.perf_counter()
    for mk in make_models().values():           # leave-one-trace-out model selection
        for g in range(ntr):
            m = groups == g
            for j in range(k):
                mk().fit(X[~m], Y[~m, j]).predict(X[m])
    t_cv = time.perf_counter() - t
    t = time.perf_counter()
    final = [make_models()["gbr"]().fit(X, Y[:, j]) for j in range(k)]
    t_fit = time.perf_counter() - t
    x1 = X[:1]
    t = time.perf_counter()
    for _ in range(200):
        [m.predict(x1) for m in final]
    res["switcher_cv_s"], res["switcher_fit_s"] = t_cv, t_fit
    res["switcher_decision_ms"] = (time.perf_counter() - t) / 200 * 1e3
    # classifier, one fold: pooled rows from three sizes (~300), 5 + 26 features
    Xc = rng.normal(size=(300, 31))
    yc = rng.integers(0, 2, 300)
    t = time.perf_counter()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xc, yc)
    res["classifier_fit_s"] = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(500):
        clf.predict_proba(Xc[:1])
    res["classifier_decision_ms"] = (time.perf_counter() - t) / 500 * 1e3
    return res


def compute(out, mem):
    """CPU time of one exact-rate pass and of one plan execution, then the evaluation total."""
    import libcachesim as lcs
    from scripts.s3fifo_tuning import NWIN, W, run_plan
    from scripts.shadow_overhead import run
    P = paths()
    t = TRACES[0]
    tune = pd.read_csv(os.path.join(out, "s3fifo_tuning_raw_f0.01.csv")).set_index("trace")
    cap = int(tune.loc[t, "capacity"])
    rec = read_records(P[t], W * NWIN)
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, "f.bin")
        rec.tofile(fn)
        native = {c: run(lcs, fn, c, cap, rep=1) for c in CANDS}
    ids = rec["id"].tolist()
    t0 = time.perf_counter()
    run_plan(lcs, ids, cap, [DEFAULT, DEFAULT, "LRU", "LRU", "LRU", "LRU"])
    plan_s = time.perf_counter() - t0
    one_pass = sum(native.values()) + sum(native[c] for c in RAND) * 4   # randomized ones 5 times
    return {"trace": t, "native_all17_s": sum(native.values()), "exact_pass_s": one_pass, "plan_exec_s": plan_s,
            "native_per_cand_s": native}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    mem, bpe, fixed, hp = memory(a.out)
    mem.to_csv(os.path.join(a.out, "hidden_costs_memory.csv"), index=False)
    tr = training()
    cp = compute(a.out, mem)
    with open(os.path.join(a.out, "hidden_costs.json"), "w") as fh:
        json.dump({"bytes_per_entry": bpe, "fixed_mb": fixed, "hashpower_mb": hp, "training": tr, "compute": cp}, fh, indent=1)

    L = ["HIDDEN COSTS", "  memory: shadows hold metadata only (block IDs and policy state), no data. Bytes per entry measured "
         "per policy as the slope of peak resident memory between caches of 200k and 800k unique blocks: "
         + ", ".join(f"{k} {v:.0f}" for k, v in bpe.items()),
         "  fixed allocation beyond a 100-block LRU (MB): " + ", ".join(f"{k} {v:.1f}" for k, v in fixed.items() if v >= 1)
         + " (others under 1 MB); entry-proportional memory below excludes these",
         "  the fixed part is libCacheSim's default hash table (2^24 buckets per cache object). Peak MB of a 20k-entry "
         "cache after 200k unique inserts, default vs table sized to the cache (2^16): "
         + ", ".join(f"{k} {v[0]:.0f} vs {v[1]:.0f}" for k, v in hp.items())
         + ". Our prototype keeps the default, so 17 shadows cost several GB; sized tables remove that"]
    for fr, g in mem.groupby("fraction"):
        L.append(f"  cache {fr:.0%} ({len(g)} traces): 17 shadows hold {g['shadow0.01_entries_ratio'].mean():.2f}x the live "
                 f"cache's entries at 1% sampling and {g['shadow0.05_entries_ratio'].mean():.2f}x at 5%; their metadata is "
                 f"{(g['shadow0.01_17_bytes'] / g['data_bytes_4k']).mean():.2%} and {(g['shadow0.05_17_bytes'] / g['data_bytes_4k']).mean():.2%} "
                 f"of the cached data at 4 KB blocks ({(g['shadow0.05_17_bytes'] / g['live_meta_bytes']).mean():.2f}x the live "
                 f"S3-FIFO's own metadata at 5%)")
    L.append(f"  learned switcher, one fold: model selection (leave-one-trace-out CV, ridge and GBR) {tr['switcher_cv_s']:.1f} s, "
             f"final fit {tr['switcher_fit_s']:.2f} s; {tr['switcher_decision_ms']:.2f} ms per decision (6 predictions)")
    L.append(f"  switch-or-stay classifier, one fold: fit {tr['classifier_fit_s'] * 1e3:.0f} ms; "
             f"{tr['classifier_decision_ms']:.2f} ms per decision")
    L.append(f"  decisions happen once per 500k requests, so per request the model costs "
             f"{tr['switcher_decision_ms'] * 1e6 / 5e5:.2f} ns (switcher) and {tr['classifier_decision_ms'] * 1e6 / 5e5:.3f} ns (classifier)")
    ev = cp["exact_pass_s"] * 38 * 3
    L.append(f"  experiment compute ({cp['trace']}, 1% cache): all 17 candidates natively {cp['native_all17_s']:.0f} s, "
             f"with 5 runs of the randomized ones {cp['exact_pass_s']:.0f} s; one plan execution in Python "
             f"{cp['plan_exec_s']:.0f} s. Exact rates for 38 traces x 3 sizes: about {ev / 3600:.1f} CPU-hours")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, "hidden_costs.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
