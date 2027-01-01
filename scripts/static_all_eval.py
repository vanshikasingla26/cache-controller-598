"""Per-window hit rates of every fixed setting of 2Q (18) and W-TinyLFU (9) on the new traces, one pass per trace and
size (native/adaptive_2q --static-all, native/adaptive_wtinylfu --static-all), for the persistence model of
scripts/persistence_bound.py. Output: results/real/static_all_{2q,wt}_raw_<i>.csv

  python -u scripts/static_all_eval.py --family 2q|wt [--shard i/n]
Jobs run in a fixed random order, so the traces done at any point are a random sample of the (trace, size) pairs.
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.wtinylfu_eval import R  # noqa: E402

BIN = {"2q": "adaptive_2q", "wt": "adaptive_wtinylfu"}


def jobs():
    base = pd.read_csv(os.path.join(R, "adaptive_s3fifo_test_raw_wide_lcs.csv"), usecols=["trace", "size", "nwin"])
    base["size"] = base["size"].round(4)
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"), usecols=["set", "trace", "size", "capacity"])
    rates = rates[rates.set == "new"].drop_duplicates(["trace", "size"])
    capm = {(t, round(f, 4)): int(c) for t, f, c in rates[["trace", "size", "capacity"]].values}
    base["cap"] = [capm.get((p.split("/")[2] + ":" + os.path.basename(p).split(".")[0], f), 0) for p, f in zip(base.trace, base["size"])]
    return base[base.cap > 0].sample(frac=1, random_state=598)  # random order: a run stopped early is a random sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["2q", "wt"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--reverse", action="store_true", help="a second worker: from the end of the order, into raw_rev")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    rawp = os.path.join(R, f"static_all_{a.family}_raw_{'rev' if a.reverse else si}.csv")
    other = os.path.join(R, f"static_all_{a.family}_raw_{si if a.reverse else 'rev'}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    todo = jobs()[["trace", "size", "nwin", "cap"]].values.tolist()[si::sn]
    for p, f, nw, cap in (todo[::-1] if a.reverse else todo):
        if os.path.exists(other):  # the other worker's results
            done |= {(t, round(z, 4)) for t, z in pd.read_csv(other, usecols=["trace", "size"]).values}
        if (p, round(f, 4)) in done:
            continue
        out = subprocess.run([os.path.join(os.path.dirname(__file__), "..", "native", BIN[a.family]), "--trace", p, "--cap",
                              str(int(cap)), "--nwin", str(int(nw)), "--static-all"], capture_output=True, text=True, check=True).stdout
        r = {"trace": p, "size": f, "nwin": int(nw), "cap": int(cap)}
        for line in out.splitlines():
            k, v = line.split(" ", 1)
            r.update({f"{k}_w{w + 1}": float(x) for w, x in enumerate(v.split())})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {p} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
