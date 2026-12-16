"""Per-window hit rates of every candidate running alone, for all traces, with the native controller.

This is the input of the headroom and lead-persistence analyses (scripts/native_analysis.py), redone on many more
traces than the Python study and with two libCacheSim versions:
  --lib v035     native/controller         (v0.3.5, the version of the Python bindings; reproduces them exactly)
  --lib master   native/controller_master  (commit 7f5efb5, with the later W-TinyLFU and S3-FIFO fixes)
Trace sets: study (our 38 traces), cp_extra (CloudPhysics w60-w99), new (the 92 traces of new_traces_manifest.csv),
beyond (key-value, CDN and photo caches of beyond_block_manifest.csv).
Each trace is replayed for up to 12M requests in 500k windows (at least 6 windows, else skipped); cache sizes are
1/5/10% of the unique blocks in the replayed part. CACHEUS, LHD and LeCaR are a single run here.

  python -u scripts/native_rates.py --lib master --out results/real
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
from shiftcache.realdata import read_records  # noqa: E402
from scripts.cost_aware_switcher import paths  # noqa: E402
from scripts.policy_selection_headroom import name_of  # noqa: E402

W, MAXW, MINW = 500000, 24, 6
SIZES = (0.01, 0.05, 0.1)
BINS = {"v035": "native/controller", "master": "native/controller_master"}


def trace_list():
    out = [("study", t.split(":")[0], t, p) for t, p in sorted(paths().items())]
    for p in sorted(glob.glob("data/cp_extra/*.zst")):
        out.append(("cp_extra", "cp", name_of(p, "cp"), p))
    for p in sorted(glob.glob("data/new/*/*.zst")):
        src = os.path.basename(os.path.dirname(p))
        out.append(("new", src, name_of(p, src), p))
    for p in sorted(glob.glob("data/beyond/*/*.zst")):   # key-value, CDN and photo caches (fetch_beyond_block.py)
        src = os.path.basename(os.path.dirname(p))
        out.append(("beyond", src, name_of(p, src), p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", choices=list(BINS), required=True)
    ap.add_argument("--sets", default="study,cp_extra,new,beyond")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    binary = os.path.join(os.path.dirname(__file__), "..", BINS[a.lib])
    rawp = os.path.join(a.out, f"native_rates_{a.lib}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for st, src, name, p in trace_list():
        if st not in a.sets.split(",") or all((name, f) in done for f in SIZES):
            continue
        rec = read_records(p, W * MAXW)
        nwin = min(MAXW, len(rec) // W)
        if nwin < MINW:
            print(f"  skip {name}: {len(rec)} requests", flush=True)
            continue
        uniq = len(np.unique(rec["id"][:nwin * W]))
        del rec
        for f in SIZES:
            if (name, f) in done:
                continue
            cap = max(1, int(uniq * f))
            hp = str(max(10, int(np.ceil(np.log2(cap))) + 1))
            pr = subprocess.run([binary, "--trace", p, "--cap", str(cap), "--window", str(W), "--nwin", str(nwin),
                                 "--hashpower", hp, "--all-fixed"], capture_output=True, text=True)
            if pr.returncode != 0:   # a few policies abort on tiny caches (tens of blocks): skip that size
                print(f"  skip {name} {f:.0%}: capacity {cap}, exit {pr.returncode}", flush=True)
                continue
            res = pr.stdout
            for line in res.splitlines():
                if line.startswith("fixed "):
                    parts = line.split()
                    rows.append({"set": st, "source": src, "trace": name, "size": f, "nwin": nwin, "unique": uniq,
                                 "capacity": cap, "cand": parts[1],
                                 **{f"w{w + 1}": float(v) for w, v in enumerate(parts[2:])}})
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {st} {name} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
