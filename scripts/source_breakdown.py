"""Per-source breakdown of the cross-source transfer gap (final-report feedback).

For each cache size and each held-out source: the learned switcher's leave-one-trace-out score on the TRAINING
sources (what model selection expected, from the switcher_v2 summary), what it actually got on the held-out source,
and the same held-out numbers for the margin rule and re-tuning S3-FIFO. Gains are hit-rate points over default
S3-FIFO, averaged over windows 2-6 and then over the source's traces; the last column of each block is the
relative miss-ratio reduction vs ARC minus default S3-FIFO (the report's metric). Meta has only 4 traces.

  python scripts/source_breakdown.py --out results/real
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.cost_aware_switcher import DEFAULT  # noqa: E402

NWIN = 6


def sfx(fr):
    return "" if fr == "0.1" else f"_f{fr}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--rates", default="_avg", help="'_avg': switchers rerun on rates corrected by fix_random_rates.py")
    a = ap.parse_args()
    o = a.out
    L, rows = [], []
    for fr in ("0.01", "0.05", "0.1"):
        tun = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_f{fr}.csv")).set_index("trace")
        sw = pd.read_csv(os.path.join(o, f"switcher_v2_raw{sfx(fr)}{a.rates}.csv"))
        mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw{a.rates}_f{fr}.csv")).set_index("trace")
        txt = open(os.path.join(o, f"switcher_v2_summary{sfx(fr)}{a.rates}.txt")).read()
        cv = {m.group(1): float(m.group(2)) for m in re.finditer(r"held-out (\w+) exact/h1: model \w+ \(CV ([-+\d.]+)\)", txt)}
        cols = lambda p: [f"{p}_w{w + 1}" for w in range(1, NWIN)]  # noqa: E731
        for t, r in tun.iterrows():
            base = r[cols(f"cont_{DEFAULT}")].values.astype(float)
            arc = r[cols("cont_ARC")].values.astype(float)
            m_arc = np.mean(1 - arc)

            def gain(v):
                v = np.asarray(v, float)
                return (v - base).mean() * 100, ((np.mean(1 - base) - np.mean(1 - v)) / m_arc * 100 if m_arc > 0 else np.nan)
            row = {"fraction": float(fr), "trace": t, "source": r.source, "cv_train": cv[r.source]}
            for k, v in (("learned", sw[(sw.trace == t) & (sw.variant == "exact_h1")][[f"w{w + 1}" for w in range(1, NWIN)]].values[0]),
                         ("learned_mini1", sw[(sw.trace == t) & (sw.variant == "mini1_h1")][[f"w{w + 1}" for w in range(1, NWIN)]].values[0]),
                         ("margin", mg.loc[t, cols("margin")].values),
                         ("retune", r[cols("retune")].values)):
                row[f"{k}_pts"], row[f"{k}_rel"] = gain(v)
            rows.append(row)
        s = pd.DataFrame([x for x in rows if x["fraction"] == float(fr)])
        L.append(f"PER-SOURCE TRANSFER, cache {float(fr):.0%}, windows 2-6. Gains over default S3-FIFO in hit-rate points "
                 "(relative miss-ratio reduction vs ARC, minus default, in brackets)")
        L.append("  source   n  learned: CV on train -> held-out   gap    margin rule        re-tune")
        for src, g in s.groupby("source"):
            L.append(f"  {src:<6} {len(g):>2}  {g.cv_train.iloc[0]:+6.2f} -> {g.learned_pts.mean():+6.2f} ({g.learned_rel.mean():+.2f}%)"
                     f"  {g.learned_pts.mean() - g.cv_train.iloc[0]:+6.2f}  {g.margin_pts.mean():+6.2f} ({g.margin_rel.mean():+.2f}%)"
                     f"  {g.retune_pts.mean():+6.2f} ({g.retune_rel.mean():+.2f}%)")
        m, lo, hi = boot((s.margin_rel - s.learned_rel).values)
        L.append(f"  margin rule minus learned switcher, all traces: {m:+.2f}% [{lo:+.2f}, {hi:+.2f}], "
                 f"margin better on {int((s.margin_rel > s.learned_rel).sum())}/{len(s)}")
    pd.DataFrame(rows).to_csv(os.path.join(o, f"source_breakdown_raw{a.rates}.csv"), index=False)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"source_breakdown_summary{a.rates}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
