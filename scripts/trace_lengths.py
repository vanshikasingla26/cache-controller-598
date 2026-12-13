"""Number of requests in every trace of the main study (for the longer-trace experiment).

  python scripts/trace_lengths.py --out results/real
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import ORACLE_GENERAL  # noqa: E402
from scripts.cost_aware_switcher import paths  # noqa: E402


def count(path):
    if not str(path).endswith((".zst", ".zstd")):
        return os.path.getsize(path) // ORACLE_GENERAL.itemsize
    import zstandard
    n = 0
    with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
        while True:
            c = r.read(1 << 24)
            if not c:
                break
            n += len(c)
    return n // ORACLE_GENERAL.itemsize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    P = paths()
    traces = pd.read_csv(os.path.join(a.out, "s3fifo_tuning_raw_avg_f0.01.csv")).trace
    d = pd.DataFrame({"trace": traces, "requests": [count(P[t]) for t in traces]})
    d.to_csv(os.path.join(a.out, "trace_lengths.csv"), index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
