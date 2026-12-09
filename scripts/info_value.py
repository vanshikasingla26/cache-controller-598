"""What information would a switcher need? (final-report feedback, second question)

The learned switcher predicts next window's gain of each expert over default S3-FIFO from what it sees in the
current window. Here the same switcher (experts, per-expert regressors, model chosen by leave-one-trace-out CV on
the training sources, switch when the predicted gain beats the measured switching cost; leave-one-source-out) is
given progressively more information about the NEXT window:
  current     current window's expert gains and workload features (what switcher_v2 sees)
  +future wl  plus the next window's workload features (one-hit share, reuse-gap histogram, ...), as if a
              perfect workload forecast were available
  +future wl only   only the next window's workload features, no current gains
  oracle      the next window's true expert gains (upper bound for this expert set)
Plans are scored with the corrected per-window rates (s3fifo_tuning_raw_avg) minus the measured switching cost per
switch, not by simulating them, so all variants are compared on the same footing. Reported as relative miss-ratio
reduction vs ARC minus default S3-FIFO, windows 2-6, mean [95% CI over traces], per cache size.

  python -u scripts/info_value.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import CANDS, DEFAULT, K, fit_k  # noqa: E402
from scripts.learned_selector import make_models  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402

NWIN = 6
VARIANTS = ("current", "+future wl", "future wl only", "oracle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    feats = pd.read_csv(os.path.join(o, "selector_features.csv"))
    fcols = [c for c in feats.columns if c not in ("trace", "split", "window", "feat_s")]
    F = {(r.trace, int(r.window)): np.nan_to_num(r[fcols].values.astype(float)) for _, r in feats.iterrows()}
    L, rows = [], []
    for fr in ("0.01", "0.05", "0.1"):
        d = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv"))
        sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
        cont = {r.trace: {c: np.array([r[f"cont_{c}_w{w + 1}"] for w in range(NWIN)], float) for c in CANDS}
                for _, r in d.iterrows()}
        src = dict(zip(d.trace, d.source))
        traces = list(d.trace)
        for held in sorted(set(src.values())):
            train = [t for t in traces if src[t] != held]
            test = [t for t in traces if src[t] == held]
            wins = pd.Series([max(CANDS, key=lambda c: cont[t][c][w]) for t in train for w in range(NWIN)])
            experts = [DEFAULT] + [c for c in wins.value_counts().index if c != DEFAULT][:K - 1]
            cs = []
            for t in train:
                plan = sw.loc[t, "plan"].split(">")
                cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
                       for w in range(1, NWIN) if plan[w] != plan[w - 1]]
            cost = max(0.0, float(np.mean(cs))) * 100

            def gains(t, w):
                return np.array([cont[t][e][w] - cont[t][DEFAULT][w] for e in experts]) * 100

            def xrow(t, w, v):  # predict window w+1 from information up to (and, for +future, about) w+1
                if v == "current":
                    return np.concatenate([gains(t, w), F[(t, w + 1)]])
                if v == "+future wl":
                    return np.concatenate([gains(t, w), F[(t, w + 1)], F[(t, w + 2)]])
                return F[(t, w + 2)]

            for v in VARIANTS:
                if v == "oracle":
                    pred = {t: np.array([gains(t, w + 1) for w in range(NWIN - 1)]) for t in test}
                else:
                    X = np.array([xrow(t, w, v) for t in train for w in range(NWIN - 1)])
                    Y = np.array([gains(t, w + 1) for t in train for w in range(NWIN - 1)])
                    g = np.array([t for t in train for w in range(NWIN - 1)])
                    cv = {}
                    for mn, mk in make_models().items():
                        sc = []
                        for tt in np.unique(g):
                            m = g == tt
                            Pm = fit_k(mk, X[~m], Y[~m], X[m])
                            sc += [Y[i, j] for i, j in zip(np.flatnonzero(m), Pm.argmax(axis=1))]
                        cv[mn] = np.mean(sc)
                    best = max(cv, key=cv.get)
                    pred = {t: fit_k(make_models()[best], X, Y, np.array([xrow(t, w, v) for w in range(NWIN - 1)]))
                            for t in test}
                for t in test:
                    plan = [DEFAULT]
                    for w in range(1, NWIN):
                        cur = experts.index(plan[-1])
                        p = pred[t][w - 1]
                        score = p - p[cur] - cost * (np.arange(len(experts)) != cur)
                        plan.append(experts[int(np.argmax(score))] if score.max() > 0 else plan[-1])
                    hr = np.array([cont[t][plan[w]][w] - cost / 100 * (plan[w] != plan[w - 1]) for w in range(1, NWIN)])
                    base = cont[t][DEFAULT][1:]
                    m_arc = np.mean(1 - cont[t]["ARC"][1:])
                    rows.append({"fraction": float(fr), "trace": t, "source": held, "variant": v,
                                 "switches": sum(plan[w] != plan[w - 1] for w in range(1, NWIN)),
                                 "gain_rel": (np.mean(1 - base) - np.mean(1 - hr)) / m_arc * 100})
        r = pd.DataFrame([x for x in rows if x["fraction"] == float(fr)])
        L.append(f"VALUE OF INFORMATION, cache {float(fr):.0%}, leave-one-source-out, plans scored with corrected rates "
                 "minus switching cost; relative miss-ratio reduction vs ARC minus default S3-FIFO, windows 2-6")
        for v in VARIANTS:
            g = r[r.variant == v]
            m, lo, hi = boot(g.gain_rel.values)
            L.append(f"  {v:<15} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]  better/worse {int((g.gain_rel > 1e-9).sum())}/"
                     f"{int((g.gain_rel < -1e-9).sum())}  switches {g.switches.mean():.2f}")
        p = r.pivot(index="trace", columns="variant", values="gain_rel")
        m, lo, hi = boot((p["+future wl"] - p["current"]).values)
        L.append(f"  +future wl minus current: {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    pd.DataFrame(rows).to_csv(os.path.join(o, "info_value_raw.csv"), index=False)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "info_value_summary.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
