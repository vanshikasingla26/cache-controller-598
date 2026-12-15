"""Pick and download block traces that were never used in this project, for the confirmation run.

Source: the public libCacheSim trace bucket (cache-datasets.s3.amazonaws.com, oracleGeneral format).
Selection (fixed before any of them is replayed; seed 598):
  msr            every MSR Cambridge trace in the bucket that is not one of our 9
  cloudphysics   every CloudPhysics trace not among our 17 (w*) or the 40 extra ones (w60-w99), up to 30 at random
  alibabaBlock   30 at random among those not among our 8, file size 20 MB to 1.5 GB
  tencentBlock   30 at random, file size 20 MB to 1.5 GB (a provider we have never used)
  metaStorage    every Meta storage block trace not among our 4
The file-size bounds only keep downloads reasonable and make most traces long enough (>= 3M requests); traces with
fewer than 3M requests are skipped at replay time and counted. Writes results/real/new_traces_manifest.csv and
downloads to data/new/<source>/.

  python scripts/fetch_new_traces.py --list        # write the manifest only
  python scripts/fetch_new_traces.py --download    # download what the manifest lists
"""
import argparse
import os
import random
import re
import subprocess
import sys
import urllib.parse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import name_of  # noqa: E402

HOST = "https://cache-datasets.s3.amazonaws.com"
ROOT = "cache_dataset_oracleGeneral/"
SETS = {"msr": "2007_msr/", "cloudphysics": "2015_cloudphysics/", "alibabaBlock": "2020_alibabaBlock/",
        "tencentBlock": "2020_tencentBlock/", "metaStorage": "2022_metaStorage/"}
LIMIT = {"cloudphysics": 30, "alibabaBlock": 30, "tencentBlock": 30}
MIN_B, MAX_B = 20e6, 1.5e9


def list_prefix(prefix):
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        x = subprocess.run(["curl", "-s", f"{HOST}/?{urllib.parse.urlencode(q)}"], capture_output=True, text=True,
                           check=True).stdout
        for blk in re.findall(r"<Contents>(.*?)</Contents>", x):
            k = re.search(r"<Key>([^<]+)</Key>", blk).group(1)
            s = int(re.search(r"<Size>(\d+)</Size>", blk).group(1))
            if k.endswith(".zst"):
                out.append((k, s))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if "<IsTruncated>true" not in x or not m:
            return out
        token = m.group(1)


def used_names():
    used = set()
    for d, tag in (("data/msr", "msr"), ("data/cp", "cp"), ("data/cp_extra", "cp"), ("data/ali", "ali"),
                   ("data/meta", "meta")):
        if os.path.isdir(d):
            used |= {name_of(os.path.join(d, f), tag).split(":", 1)[1] for f in os.listdir(d)}
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    man = os.path.join(a.out, "new_traces_manifest.csv")
    if a.list:
        used, rows = used_names(), []
        rng = random.Random(598)
        for src, pre in SETS.items():
            keys = list_prefix(ROOT + pre)
            cand = []
            for k, s in keys:
                b = os.path.basename(k)
                nm = name_of(k, src).split(":", 1)[1]
                if nm in used or b.split(".")[0] in used:
                    continue
                if src in LIMIT and not (MIN_B <= s <= MAX_B):
                    continue
                cand.append((k, s))
            cand.sort()
            pick = rng.sample(cand, min(LIMIT[src], len(cand))) if src in LIMIT else cand
            rows += [{"source": src, "key": k, "bytes": s} for k, s in sorted(pick)]
            print(f"{src}: {len(keys)} in bucket, {len(cand)} eligible, picked {len(pick)}", flush=True)
        pd.DataFrame(rows).to_csv(man, index=False)
    if a.download:
        m = pd.read_csv(man)
        for r in m.itertuples():
            d = os.path.join("data", "new", r.source)
            os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, os.path.basename(r.key))
            if os.path.exists(fn) and os.path.getsize(fn) == r.bytes:
                continue
            subprocess.run(["curl", "-s", "-f", "-o", fn, f"{HOST}/{r.key}"], check=True)
            print(f"  {fn} {r.bytes / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
