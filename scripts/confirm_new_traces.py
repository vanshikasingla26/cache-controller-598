"""Confirmation on traces that played no part in designing or tuning the rules.

The rule settings were frozen in results/real/frozen_rules.json (commit "Freeze rule settings ...") before any of
these traces was downloaded. Each new trace is replayed by the native controller (native/controller) with those
settings, unchanged:
  default     S3-FIFO(s=0.1,t=2) alone                      (the baseline)
  ARC         ARC alone                                     (for the normalization used throughout)
  margin_s5   margin rule on 5% shadows                     (frozen margin)
  persist_s5  persistence-weighted history rule, 5% shadows (frozen smoother and margin)
  persist_x   the same rule on full-size shadows (exact rates)
  history_s5  history rule alone (no persistence weighting), 5% shadows, frozen settings (ablation)
  model_s5    break-even rule (switch when the smoothed lead > cost * (1 - rho) / rho), 5% shadows: no tuned margin,
              the frozen switching cost and the persistence rule's smoother. Added after the first confirmation runs,
              so on those traces it is not a confirmation in the same sense.
Gains are the relative miss-ratio reduction over default S3-FIFO in % of ARC's misses, windows 2..n, as elsewhere.
A trace is replayed for up to 12M requests (24 windows of 500k); traces with fewer than 3M requests are skipped.
Cache sizes are 1/5/10% of the unique blocks in the replayed part.

  python -u scripts/confirm_new_traces.py --traces 'data/new/*/*.zst' --out results/real
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import boot, name_of  # noqa: E402

BIN = os.path.join(os.path.dirname(__file__), "..", "native", "controller")
W, MAXREQ, MINREQ = 500000, 12000000, 3000000
SIZES = (0.01, 0.05, 0.1)


def native(trace, cap, nwin, extra, binary=BIN):
    p = subprocess.run([binary, "--trace", trace, "--cap", str(cap), "--window", str(W), "--nwin", str(nwin)] + extra,
                       capture_output=True, text=True, check=True)
    out = dict(line.split(" ", 1) for line in p.stdout.splitlines())
    return out["plan"], np.array([float(x) for x in out["hr"].split()])


def main():
    global W
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="glob(s) of oracleGeneral .zst files, space-separated")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--bin", default=BIN, help="controller binary (native/controller_master for the version check)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--rate", type=float, default=0.05, help="shadow sampling rate (sensitivity runs)")
    ap.add_argument("--window", type=int, default=W, help="window length in requests (sensitivity runs)")
    ap.add_argument("--cands", default="", help="comma-separated candidate subset (sensitivity runs)")
    ap.add_argument("--only", default="", help="comma-separated runs to do, e.g. default,ARC,persist_s5")
    ap.add_argument("--no-exact", action="store_true", help="skip persist_x (full-size shadows), the slowest run")
    ap.add_argument("--allow-trained", action="store_true",
                    help="also run traces the settings were tuned on (library-version check only)")
    a = ap.parse_args()
    W = a.window
    fz = json.load(open(os.path.join(a.out, "frozen_rules.json")))
    files = sorted(p for g in a.traces.split() for p in glob.glob(g))
    trained = set(fz["trained_on"])
    rawp = os.path.join(a.out, f"confirm_new_traces_raw{a.tag}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["file"], round(r["size"], 4)) for r in rows}
    T0 = time.time()
    for fn in files:
        src = os.path.basename(os.path.dirname(fn))
        name = name_of(fn, src).split(":", 1)[1]
        if (f"{src}:{name}" in trained and not a.allow_trained) or all((fn, f) in done for f in SIZES):
            continue
        rec = read_records(fn, MAXREQ)
        nwin = min(MAXREQ, len(rec)) // W
        if len(rec) < MINREQ:
            print(f"  skip {fn}: {len(rec)} requests", flush=True)
            continue
        uniq = len(np.unique(rec["id"][:nwin * W]))
        del rec
        for f in SIZES:
            if (fn, f) in done:
                continue
            cap = max(1, int(uniq * f))
            r = {"file": fn, "source": src, "trace": name, "size": f, "nwin": nwin, "unique": uniq, "capacity": cap}
            key = f"{f:g}_shadow5"
            fx = fz["rules"][f"{f:g}_exact"]
            runs = {"default": ["--plain"], "ARC": ["--fixed", "ARC"], "WTinyLFU": ["--fixed", "WTinyLFU"],
                    "margin_s5": ["--rule", "margin", "--margin", str(fz["rules"][key]["margin"]["margin"])],
                    "persist_s5": ["--rule", "persist", "--smoother", fz["rules"][key]["persist"]["smoother"],
                                   "--param", str(fz["rules"][key]["persist"]["param"]),
                                   "--margin", str(fz["rules"][key]["persist"]["margin"])],
                    "persist_x": ["--rule", "persist", "--rate", "1", "--smoother", fx["persist"]["smoother"],
                                  "--param", str(fx["persist"]["param"]), "--margin", str(fx["persist"]["margin"])]}
            hh = fz["rules"][key]["history"]
            runs["history_s5"] = ["--rule", "history", "--smoother", hh["smoother"], "--param", str(hh["param"]),
                                  "--margin", str(hh["margin"])]
            mp = fz["rules"][key]["persist"]
            runs["model_s5"] = ["--rule", "model", "--cost", str(fz["rules"][key]["switch_cost_points"]),
                                "--smoother", mp["smoother"], "--param", str(mp["param"])]
            if a.no_exact:
                runs.pop("persist_x")
            for k in ("margin_s5", "history_s5", "persist_s5", "model_s5"):
                runs[k] = runs[k] + ["--rate", str(a.rate)] + (["--cands", a.cands] if a.cands else [])
            if a.only:
                runs = {k: v for k, v in runs.items() if k in a.only.split(",")}
            hp = ["--hashpower", str(max(10, int(np.ceil(np.log2(cap))) + 1))]
            for k, ex in runs.items():
                plan, hr = native(fn, cap, nwin, ex + hp, a.bin)
                r[f"{k}_plan"] = plan
                r[f"{k}_switches"] = sum(x != y for x, y in zip(plan.split(">")[1:], plan.split(">")[:-1]))
                r.update({f"{k}_w{w + 1}": hr[w] for w in range(nwin)})
            rows.append(r)
            pd.DataFrame(rows).to_csv(rawp, index=False)
            print(f"  {src}:{name} {f:.0%} ({(time.time() - T0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    if not len(df):
        return
    L = [f"{'LIBRARY CHECK' if a.allow_trained else 'CONFIRMATION ON NEW TRACES'} with the frozen settings (native controller {os.path.basename(a.bin)}): {df.drop_duplicates('file').shape[0]} "
         f"traces from {sorted(df.source.unique())}, up to 12M requests. Gain over default S3-FIFO in % of ARC's "
         "misses, windows 2..n: mean [95% CI] | median | better/worse | switches; and hit-rate points."]
    for f in SIZES:
        g = df[np.isclose(df["size"], f)]
        L.append(f"  cache {f:.0%} ({len(g)} traces)")
        for k in [k for k in ("WTinyLFU", "margin_s5", "history_s5", "persist_s5", "model_s5", "persist_x") if f"{k}_w1" in g.columns]:
            v, pts = [], []
            for _, r in g.iterrows():
                ws = range(1, int(r.nwin))
                dm = np.mean([1 - r[f"default_w{w + 1}"] for w in ws])
                am = np.mean([1 - r[f"ARC_w{w + 1}"] for w in ws])
                km = np.mean([1 - r[f"{k}_w{w + 1}"] for w in ws])
                v.append((dm - km) / am * 100)
                pts.append((dm - km) * 100)
            v = np.array(v)
            m, lo, hi = boot(v)
            L.append(f"    {k:<10} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] | median {np.median(v):+.2f} | "
                     f"{int((v > 1e-9).sum())}/{int((v < -1e-9).sum())} | switches {g[f'{k}_switches'].mean():.1f} | "
                     f"{np.mean(pts):+.2f} pts")
        gain = {}
        for k in [k for k in ("margin_s5", "persist_s5") if f"{k}_w1" in g.columns]:
            gain[k] = np.array([(np.mean([1 - r[f"default_w{w + 1}"] for w in range(1, int(r.nwin))])
                                 - np.mean([1 - r[f"{k}_w{w + 1}"] for w in range(1, int(r.nwin))]))
                                / np.mean([1 - r[f"ARC_w{w + 1}"] for w in range(1, int(r.nwin))]) * 100
                                for _, r in g.iterrows()])
        if "persist_s5" in gain and "margin_s5" in gain:
            rng = np.random.default_rng(0)
            v = gain["persist_s5"]
            flips = rng.choice([-1, 1], size=(20000, len(v)))
            p_zero = float(np.mean(np.abs((flips * v).mean(axis=1)) >= abs(v.mean())))
            dd = gain["persist_s5"] - gain["margin_s5"]
            nz = dd[np.abs(dd) > 1e-9]
            p_w = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
            L.append(f"    persist_s5 > 0: sign-flip permutation p {p_zero:.4f}; persist_s5 minus margin_s5 "
                     f"{dd.mean():+.2f} ({int((nz > 0).sum())}/{int((nz < 0).sum())}), Wilcoxon p {p_w:.3f}")
        for src, gs in g.groupby("source"):
            v = [((np.mean([1 - r[f'default_w{w + 1}'] for w in range(1, int(r.nwin))])
                   - np.mean([1 - r[f'persist_s5_w{w + 1}'] for w in range(1, int(r.nwin))]))
                  / np.mean([1 - r[f'ARC_w{w + 1}'] for w in range(1, int(r.nwin))]) * 100) for _, r in gs.iterrows()]
            L.append(f"      persist_s5 on {src}: {np.mean(v):+.2f}% over {len(v)} traces")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(a.out, f"confirm_new_traces{a.tag}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
