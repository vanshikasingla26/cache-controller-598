"""In-place tuning inside CacheLib (native/cachelib/mm2q_tune): Lru2QAllocator (MM2Q) re-tuned with overridePoolConfig.

The 12 live-cache traces (scripts/blockcache_eval.py, seed 598), first 12M requests, 4000-byte values, cache memory
set so the pool holds about 5% of the trace's blocks (4710 bytes per item, measured), fixed CacheLib default split
(hot 30 / cold 30) vs in-place tuning over 9 splits from miniature CacheLib caches.
Reports, over windows 2..n: misses saved (% of the fixed cache's misses) and hit-ratio change (points).
Output: results/real/cachelib_raw.csv and cachelib.txt
With --all: every new trace at 1% and 5% caches (results/real/cachelib_all_raw.csv, cachelib_all.txt); gains are
also given in % of ARC's misses (ARC from confirm_new_traces_raw_new_libmaster.csv, same capacity in blocks).

  python -u scripts/cachelib_eval.py [--all]
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.blockcache_eval import picks_and_caps  # noqa: E402

N = os.path.join(os.path.dirname(__file__), "..", "native")
R = "results/real"
BYTES_PER_ITEM = 4710
IDS = os.environ.get("IDS_DIR", "/tmp/ids")
SHADOW_MIN = 64 << 20  # shadows are at least this large (mm2q_tune), or the live cache's size if that is smaller
MIN_BYTES = 8 << 20  # CacheLib needs at least two 4 MB slabs (a 122 KB cache aborts); smaller caches are skipped


def run_all(a):
    c = pd.read_csv(os.path.join(R, "confirm_new_traces_raw_new_libmaster.csv"))
    c["size"] = c["size"].round(4)
    c = c[c["size"].isin([0.01, 0.05])]
    rawp = os.path.join(R, "cachelib_all_raw.csv" if not a.reverse else "cachelib_all_raw_rev.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    others = [x for x in (os.path.join(R, "cachelib_all_raw.csv"), os.path.join(R, "cachelib_all_raw_rev.csv")) if x != rawp]
    os.makedirs(IDS, exist_ok=True)
    order = sorted(c.file.unique())
    for p in (order[::-1] if a.reverse else order):
        done = {(r["trace"], round(r["size"], 4), r["mode"]) for r in rows}
        for o in others:  # the other process's results (it runs from the other end)
            if os.path.exists(o):
                done |= {(r["trace"], round(r["size"], 4), r["mode"]) for r in pd.read_csv(o).to_dict("records")}
        todo = [(round(f, 4), int(cap)) for f, cap in c[c.file == p][["size", "capacity"]].values
                if not all((p, round(f, 4), m) in done for m in ("fixed", "tuned"))
                and int(cap) * BYTES_PER_ITEM >= MIN_BYTES]
        if not todo:
            continue
        if a.summary:
            continue
        idf = os.path.join(IDS, os.path.basename(p) + (".rev" if a.reverse else "") + ".bin")
        subprocess.run([f"{N}/dump_ids", "--trace", p, "--out", idf, "--nreq", "12000000"], check=True, capture_output=True)
        for f, cap in todo:
            for mode in ("fixed", "tuned"):
                if (p, f, mode) in done:
                    continue
                out = subprocess.run([f"{N}/cachelib/build/mm2q_tune", "--ids", idf, "--bytes", str(cap * BYTES_PER_ITEM)] +
                                     (["--tune"] if mode == "tuned" else []), capture_output=True, text=True, check=True).stdout
                d = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
                hr = [float(x) for x in d["hr"].split()]
                rows.append({"trace": p, "size": f, "mode": mode, "cap": cap, "items": int(d["items"]), "plan": d["plan"],
                             "time_s": float(d["time_s"]), **{f"w{i + 1}": v for i, v in enumerate(hr)}})
                pd.DataFrame(rows).to_csv(rawp, index=False)
                print(f"  {p} {f:.0%} {mode}: items {rows[-1]['items']} {rows[-1]['time_s']:.0f} s", flush=True)
        os.remove(idf)
    df = all_rows()
    cm = c.set_index(["file", "size"])
    L = ["CACHELIB (Lru2QAllocator / MM2Q), all new traces, first 12M requests, 4000-byte values. In-place tuning of the "
         "hot/cold split vs CacheLib's default (30/30), windows 2..n: mean [95% CI] | tuned better/worse"]
    for f in (0.01, 0.05):
        g = df[np.isclose(df["size"], f)]
        fx, tu = g[g["mode"] == "fixed"].set_index("trace"), g[g["mode"] == "tuned"].set_index("trace")
        ks = [k for k in fx.index if k in tu.index and (k, f) in cm.index]
        sv, ar, dh = [], [], []
        for k in ks:
            nw = int(cm.loc[(k, f)].nwin)
            ws = [w for w in range(1, nw) if f"w{w + 1}" in fx.columns and not np.isnan(fx.loc[k, f"w{w + 1}"])]
            mf = np.mean([1 - fx.loc[k, f"w{w + 1}"] for w in ws]); mt = np.mean([1 - tu.loc[k, f"w{w + 1}"] for w in ws])
            arc = np.mean([1 - cm.loc[(k, f), f"ARC_w{w + 1}"] for w in ws])
            sv.append((mf - mt) / mf * 100); ar.append((mf - mt) / arc * 100); dh.append((mf - mt) * 100)
        L.append(f"  cache {f:.0%} ({len(ks)} traces)")
        for name, v in [("misses saved (% of fixed)", sv), ("gain (% of ARC's misses)", ar), ("hit ratio change (points)", dh)]:
            v = np.array(v); m, lo, hi = boot(v)
            L.append(f"    {name:<26} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
        L.append(f"    losses over 1% of ARC's misses: {int((np.array(ar) < -1).sum())}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "cachelib_all.txt"), "w").write(txt + "\n")


def all_rows():
    d = pd.concat([pd.read_csv(os.path.join(R, x)) for x in ("cachelib_all_raw.csv", "cachelib_all_raw_rev.csv")
                   if os.path.exists(os.path.join(R, x))]).drop_duplicates(["trace", "size", "mode"])
    d["size"] = d["size"].round(4)
    sp = os.path.join(R, "cachelib_small_raw.csv")
    if os.path.exists(sp):  # the corrected tuned runs replace the first ones
        s = pd.read_csv(sp)
        s["size"] = s["size"].round(4)
        key = set(zip(s.trace, s["size"], s["mode"]))
        d = pd.concat([d[[k not in key for k in zip(d.trace, d["size"], d["mode"])]], s], ignore_index=True)
    return d


def rerun_small():
    d = all_rows()
    t = d[(d["mode"] == "tuned") & (d.cap * BYTES_PER_ITEM < SHADOW_MIN)]
    sp = os.path.join(R, "cachelib_small_raw.csv")
    rows = pd.read_csv(sp).to_dict("records") if os.path.exists(sp) else []
    done = {(r["trace"], round(r["size"], 4)) for r in rows}
    os.makedirs(IDS, exist_ok=True)
    for p, g in t.groupby("trace"):
        todo = [(f, int(c)) for f, c in g[["size", "cap"]].values if (p, round(f, 4)) not in done]
        if not todo:
            continue
        idf = os.path.join(IDS, os.path.basename(p) + ".small.bin")
        subprocess.run([f"{N}/dump_ids", "--trace", p, "--out", idf, "--nreq", "12000000"], check=True, capture_output=True)
        for f, cap in todo:
            out = subprocess.run([f"{N}/cachelib/build/mm2q_tune", "--ids", idf, "--bytes", str(cap * BYTES_PER_ITEM), "--tune"],
                                 capture_output=True, text=True, check=True).stdout
            dd = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
            hr = [float(x) for x in dd["hr"].split()]
            rows.append({"trace": p, "size": f, "mode": "tuned", "cap": cap, "items": int(dd["items"]), "plan": dd["plan"],
                         "time_s": float(dd["time_s"]), "shadow_rate": float(dd["shadow_rate"]),
                         **{f"w{i + 1}": v for i, v in enumerate(hr)}})
            pd.DataFrame(rows).to_csv(sp, index=False)
            print(f"  {p} {f:.0%} cap {cap}: {float(dd['time_s']):.0f} s", flush=True)
        os.remove(idf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="with --all: work from the last trace (a second process)")
    ap.add_argument("--summary", action="store_true", help="with --all: only summarize")
    ap.add_argument("--rerun-small", action="store_true",
                    help="rerun the tuned runs whose live cache is under 64 MB, with shadows no larger than the live cache "
                         "(the first --all runs used 64 MB shadows there, larger than the cache they modeled)")
    a = ap.parse_args()
    if a.rerun_small:
        return rerun_small()
    if a.all:
        return run_all(a)
    picks, caps = picks_and_caps()
    rawp = os.path.join(R, "cachelib_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], r["mode"]) for r in rows}
    os.makedirs(IDS, exist_ok=True)
    for p in picks:
        if all((p, m) in done for m in ("fixed", "tuned")):
            continue
        idf = os.path.join(IDS, os.path.basename(p) + ".bin")
        subprocess.run([f"{N}/dump_ids", "--trace", p, "--out", idf, "--nreq", "12000000"], check=True, capture_output=True)
        for mode in ("fixed", "tuned"):
            if (p, mode) in done:
                continue
            out = subprocess.run([f"{N}/cachelib/build/mm2q_tune", "--ids", idf, "--bytes", str(caps[p] * BYTES_PER_ITEM)] +
                                 (["--tune"] if mode == "tuned" else []), capture_output=True, text=True, check=True).stdout
            d = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
            hr = [float(x) for x in d["hr"].split()]
            r = {"trace": p, "mode": mode, "cap": caps[p], "items": int(d["items"]), "plan": d["plan"],
                 "time_s": float(d["time_s"]), "hr_mean": float(np.mean(hr[1:])), **{f"w{i + 1}": v for i, v in enumerate(hr)}}
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {p} {mode}: items {r['items']} hr {r['hr_mean']:.4f} {r['time_s']:.0f} s", flush=True)
        os.remove(idf)
    df = pd.DataFrame(rows)
    f, t = df[df["mode"] == "fixed"].set_index("trace"), df[df["mode"] == "tuned"].set_index("trace")
    ks = [k for k in f.index if k in t.index]
    f, t = f.loc[ks], t.loc[ks]
    saved = ((1 - f.hr_mean) - (1 - t.hr_mean)) / (1 - f.hr_mean) * 100
    dhr = (t.hr_mean - f.hr_mean) * 100
    L = [f"CACHELIB (Lru2QAllocator / MM2Q), {len(ks)} traces, first 12M requests, ~5% cache, 4000-byte values. In-place tuning "
         "of the hot/cold split vs CacheLib's default (30/30), windows 2..n: mean [95% CI] | tuned better/worse"]
    for name, v in [("misses saved (% of fixed)", saved), ("hit ratio change (points)", dhr)]:
        m, lo, hi = boot(np.array(v))
        L.append(f"  {name:<26} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {int((v > 1e-9).sum())}/{int((v < -1e-9).sum())}")
    splits = [x for p in t.plan for x in p.split(">")[1:]]
    L.append(f"  splits in force after the first window: default 30/30 in {np.mean([s == '30/30' for s in splits]) * 100:.0f}% "
             f"of windows; most common {pd.Series(splits).value_counts().index[0]}")
    L.append(f"  replay time: fixed median {f.time_s.median():.0f} s, tuned median {t.time_s.median():.0f} s (shadows are full "
             "CacheLib caches, at least 64 MB each, so the sample is larger than 5% on small caches)")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "cachelib.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
