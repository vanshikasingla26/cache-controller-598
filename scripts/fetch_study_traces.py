"""Download the 38 study traces from the libCacheSim dataset bucket into data/{ali,cp,meta,msr}/, under the file names the
study results use (results/real/confirm_new_traces_raw_libmaster.csv). Only needed for scripts that read the study
trace files themselves (scripts/persistence_prediction.py computes workload features from them).

  python scripts/fetch_study_traces.py
"""
import os
import subprocess

import pandas as pd

HOST = "https://cache-datasets.s3.amazonaws.com/cache_dataset_oracleGeneral"
PREFIX = {"ali": "2020_alibabaBlock", "cp": "2015_cloudphysics", "meta": "2022_metaStorage", "msr": "2007_msr"}


def remote_name(src, local):
    b = os.path.basename(local)
    if src == "msr":
        b = b.replace("_oracleGeneral.zst", ".oracleGeneral.zst")
    return f"{HOST}/{PREFIX[src]}/{b}"


def main():
    c = pd.read_csv("results/real/confirm_new_traces_raw_libmaster.csv")
    for f in sorted(c.file.unique()):
        if os.path.exists(f):
            continue
        src = f.split("/")[1]
        os.makedirs(os.path.dirname(f), exist_ok=True)
        url = remote_name(src, f)
        r = subprocess.run(["curl", "-s", "-f", "-o", f + ".part", url])
        if r.returncode:
            print("  failed", url, flush=True)
            continue
        os.rename(f + ".part", f)
        print(f"  {f} {os.path.getsize(f) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
