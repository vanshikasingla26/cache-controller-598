"""More non-block traces for the byte-size evaluation, picked by rule before any replay (everything eligible):
  twitter     the Twitter key-value clusters not in the beyond set (all files over 1.5 GB)
  metaKV      the metaKV files not in the beyond set
  wiki        the wiki file not in the beyond set
  tencentPhoto the tencentPhoto file not in the beyond set
  thinkahead  every 2026-alibaba-thinkahead trace of at least 20 MB
Of any file over 400 MB only the first 400 MB is downloaded (a prefix of the request stream; the evaluation replays at
most 12M requests). Writes results/real/more_traces_manifest.csv; downloads to data/more/<source>/.

  python scripts/fetch_more_traces.py --list && python scripts/fetch_more_traces.py --download
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.fetch_new_traces import HOST, ROOT, list_prefix  # noqa: E402

PREFIX_BYTES = 400_000_000
SETS = {"twitter": "2020_twitter/", "metaKV": "2022_metaKV/", "wiki": "2019_wiki/", "tencentPhoto": "2018_tencentPhoto/",
        "thinkahead": "2026-alibaba-thinkahead/"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    man = "results/real/more_traces_manifest.csv"
    if a.list:
        have = set(pd.read_csv("results/real/beyond_block_manifest.csv").key)
        rows = []
        for src, pre in SETS.items():
            for k, s in list_prefix(ROOT + pre):
                if k in have or not k.endswith(".zst"):
                    continue
                if src == "twitter" and s <= 1.5e9:
                    continue
                if src == "thinkahead" and s < 20e6:
                    continue
                rows.append({"source": src, "key": k, "bytes": min(s, PREFIX_BYTES), "partial": s > PREFIX_BYTES})
        pd.DataFrame(rows).to_csv(man, index=False)
        print(pd.DataFrame(rows).groupby("source").agg(n=("key", "size"), gb=("bytes", lambda x: x.sum() / 1e9)))
    if a.download:
        for _, r in pd.read_csv(man).iterrows():
            out = os.path.join("data/more", r.source, os.path.basename(r.key))
            if os.path.exists(out):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cmd = ["curl", "-s", "-f", "-o", out + ".part"] + (["-r", f"0-{PREFIX_BYTES - 1}"] if r.partial else []) + \
                  [f"{HOST}/{r.key}"]
            if subprocess.run(cmd).returncode == 0:
                os.rename(out + ".part", out)
                print(f"  {out} {os.path.getsize(out) / 1e6:.0f} MB", flush=True)
            else:
                print("  failed", r.key, flush=True)


if __name__ == "__main__":
    main()
