"""Traces from caches that are not block caches (key-value, CDN, photo), for the beyond-block check.

Same bucket as fetch_new_traces.py. Picked before any replay (no random choice needed: everything eligible):
  twitter        every Twitter key-value cluster trace (10% sample files) of 20 MB to 1.5 GB
  metaCDN        all three Meta CDN traces
  metaKV, wiki, tencentPhoto   the two (one) smallest files of each set
Of any file over 400 MB only the first 400 MB is downloaded: a prefix of the request stream (zstd decompresses a
prefix), enough for the 12M requests replayed (disk space).
Object sizes are ignored here as everywhere else in the study (every object counts as one block), so these results
are about the policy-switching mechanism, not about byte hit rates of these caches. Writes
results/real/beyond_block_manifest.csv, downloads to data/beyond/<source>/.

  python scripts/fetch_beyond_block.py --list && python scripts/fetch_beyond_block.py --download
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.fetch_new_traces import HOST, ROOT, list_prefix  # noqa: E402

PREFIX_BYTES = 400_000_000
PARTIAL = {"metaKV": ("2022_metaKV/", 2), "wiki": ("2019_wiki/", 2), "tencentPhoto": ("2018_tencentPhoto/", 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    man = os.path.join(a.out, "beyond_block_manifest.csv")
    if a.list:
        rows = []
        for k, s in list_prefix(ROOT + "2020_twitter/"):
            if 20e6 <= s <= 1.5e9:
                rows.append({"source": "twitter", "key": k, "bytes": min(s, PREFIX_BYTES), "partial": s > PREFIX_BYTES})
        for k, s in list_prefix(ROOT + "2022_metaCDN/"):
            rows.append({"source": "metaCDN", "key": k, "bytes": min(s, PREFIX_BYTES), "partial": s > PREFIX_BYTES})
        for src, (pre, n) in PARTIAL.items():
            ks = sorted(list_prefix(ROOT + pre), key=lambda x: x[1])[:n]   # the smallest files of the set
            rows += [{"source": src, "key": k, "bytes": min(s, PREFIX_BYTES), "partial": s > PREFIX_BYTES} for k, s in ks]
        pd.DataFrame(rows).to_csv(man, index=False)
        print(pd.DataFrame(rows).groupby("source").size().to_dict())
    if a.download:
        for r in pd.read_csv(man).itertuples():
            d = os.path.join("data", "beyond", r.source)
            os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, os.path.basename(r.key))
            if os.path.exists(fn) and os.path.getsize(fn) == r.bytes:
                continue
            cmd = ["curl", "-s", "-f", "-o", fn, f"{HOST}/{r.key}"]
            if r.partial:
                cmd[1:1] = ["-r", f"0-{PREFIX_BYTES - 1}"]
            subprocess.run(cmd, check=True)
            print(f"  {fn} {r.bytes / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
