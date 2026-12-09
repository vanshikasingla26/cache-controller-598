"""Per-window rates and features for the extra CloudPhysics traces (learning curve, final-report feedback).

For every trace in --data (40 CloudPhysics traces, w60-w99, not among the 17 used elsewhere), first 3M requests,
six 500k windows, and every cache size (1%, 5%, 10% of the unique objects in those 3M requests):
  deterministic candidates (8 S3-FIFO settings and the 6 deterministic policies): native libCacheSim runs on
      growing prefixes, differenced (exact for deterministic policies, same as s3fifo_tuning.py)
  CACHEUS, LHD, LeCaR: mean of 5 continuous per-request runs (same as seed_average.py / fix_random_rates.py)
Writes cp_extra_rates_f{fr}.csv in the s3fifo_tuning_raw layout (cont_{cand}_w{w}), and the selector features of
every window (learned_selector.window_features) to cp_extra_features.csv.

  python -u scripts/cp_extra_rates.py --data /path/to/cp_extra --fraction 0.01 --out results/real
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import POL  # noqa: E402
from scripts.s3fifo_tuning import SETTINGS, W, NWIN, make  # noqa: E402
from scripts.learned_selector import window_features  # noqa: E402
from scripts.seed_average import RAND, window_rates  # noqa: E402


def prefix_rates(lcs, fn, cand, cap):
    hits = [0.0]
    for k in range(1, NWIN + 1):
        rp = lcs.ReaderInitParam(ignore_obj_size=True)
        rp.cap_at_n_req = k * W
        rd = lcs.TraceReader(trace=fn, trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE, reader_init_params=rp)
        miss, _ = make(lcs, cand, cap).process_trace(rd)
        hits.append((1 - miss) * k * W)
    return np.diff(hits) / W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tmp", default="/tmp/cp_extra")
    a = ap.parse_args()
    import libcachesim as lcs
    os.makedirs(a.tmp, exist_ok=True)
    fr = f"{a.fraction:g}"
    rawp = os.path.join(a.out, f"cp_extra_rates_f{fr}.csv")
    featp = os.path.join(a.out, "cp_extra_features.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    T0 = time.time()
    for path in sorted(glob.glob(os.path.join(a.data, "*.oracleGeneral.bin.zst"))):
        name = "cp:" + os.path.basename(path).split(".")[0]
        if name in done:
            continue
        rec = read_records(path, W * NWIN)
        ids = rec["id"]
        cap = max(1, int(len(np.unique(ids)) * a.fraction))
        fn = os.path.join(a.tmp, f"t_{fr}.bin")
        rec.tofile(fn)
        r = {"trace": name, "source": "cp", "capacity": cap}
        for c in list(SETTINGS) + [p for p in POL if p not in RAND]:
            v = prefix_rates(lcs, fn, c, cap)
            r.update({f"cont_{c}_w{w + 1}": v[w] for w in range(NWIN)})
        os.remove(fn)
        idl = ids.astype(np.uint64).tolist()
        for c in RAND:
            v = np.mean([window_rates(lcs, idl, c, cap) for _ in range(a.runs)], axis=0)
            r.update({f"cont_{c}_w{w + 1}": v[w] for w in range(NWIN)})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        if a.fraction == 0.1:   # features do not depend on cache size; computed once
            feats = pd.read_csv(featp).to_dict("records") if os.path.exists(featp) else []
            if name not in {f["trace"] for f in feats}:
                keys, seen = ids.astype(np.int64), {}
                for j in range(NWIN):
                    t = time.perf_counter()
                    f = window_features(keys[j * W:(j + 1) * W], seen, j * W)
                    feats.append({"trace": name, "split": "extra", "window": j + 1,
                                  "feat_s": time.perf_counter() - t, **f})
                pd.DataFrame(feats).to_csv(featp, index=False)
        print(f"  {name} ({(time.time() - T0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
