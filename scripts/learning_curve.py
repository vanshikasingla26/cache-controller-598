"""Learning curve for the learned switcher on CloudPhysics (final-report feedback: does more training data help?).

Test set is fixed: the 17 CloudPhysics traces used everywhere else. Training set: the 21 Alibaba, Meta and MSR
traces plus k extra CloudPhysics traces (w60-w99, never tested on), k = 0, 10, 20, 30, 40; for k < 40 we draw
--draws random subsets. k = 0 is the leave-one-source-out setting of switcher_v2 for held-out CloudPhysics.

The switcher is switcher_v2's exact/h1 variant, unchanged: experts = default S3-FIFO plus the K-1 most frequent
per-window winners among training traces; one regressor per expert predicts next window's gain over default from
this window's gains and workload features; the model (ridge or gbr) is picked by leave-one-trace-out CV on the
training set; it switches when the predicted gain beats the switching cost. The switching cost is measured on the
21 non-CloudPhysics training traces only (switching_raw_avg), so it is the same for every k and only the data the
model learns from changes. Window rates are the corrected ones (randomized policies averaged over 5 continuous
runs). Each test plan is simulated with run_plan (carry mechanics); results are relative miss-ratio reduction vs
ARC minus default S3-FIFO on windows 2-6, plus the margin rule's held-out CloudPhysics result for reference.

  python -u scripts/learning_curve.py --fraction 0.01 --out results/real
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT, K, fit_k, paths  # noqa: E402
from scripts.learned_selector import make_models  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, run_plan  # noqa: E402

KS = (0, 10, 20, 30, 40)


def rel(v, base, arc):
    m = np.mean(1 - arc[1:])
    return (np.mean(1 - base[1:]) - np.mean(1 - np.asarray(v)[1:])) / m * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.01)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--ks", default="0,10,20,30,40")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    KS = tuple(int(x) for x in a.ks.split(","))
    fr = f"{a.fraction:g}"
    o = a.out
    base = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv"))
    extra = pd.read_csv(os.path.join(o, f"cp_extra_rates_f{fr}.csv"))
    rates = pd.concat([base, extra], ignore_index=True).set_index("trace")
    sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
    feats = pd.concat([pd.read_csv(os.path.join(o, "selector_features.csv")),
                       pd.read_csv(os.path.join(o, "cp_extra_features.csv"))], ignore_index=True)
    fcols = [c for c in feats.columns if c not in ("trace", "split", "window", "feat_s")]
    F = {(r.trace, int(r.window)): r[fcols].values.astype(float) for _, r in feats.iterrows()}
    cont = {t: {c: np.array([rates.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)], float) for c in CANDS}
            for t in rates.index}
    # same trace order as switcher_v2, so k = 0 reproduces its held-out CloudPhysics result exactly (gradient
    # boosting subsamples rows, so its fit depends on row order)
    test = [t for t in base.trace if t.startswith("cp:")]
    other = [t for t in base.trace if not t.startswith("cp:")]
    pool = sorted(extra.trace)
    P = paths()

    cs = []
    for t in other:
        plan = sw.loc[t, "plan"].split(">")
        cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
               for w in range(1, NWIN) if plan[w] != plan[w - 1]]
    cost = max(0.0, float(np.mean(cs))) * 100

    rng = np.random.default_rng(0)
    sets = []
    for k in KS:
        draws = 1 if k in (0, len(pool)) else a.draws
        for d in range(draws):
            sets.append((k, d, sorted(rng.choice(pool, size=k, replace=False).tolist()) if k else []))

    rawp = os.path.join(o, f"learning_curve_raw_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["k"], r["draw"]) for r in rows}
    plan_cache, T0 = {}, time.time()
    ids_cache = {}
    for k, d, ext in sets:
        if (k, d) in done:
            continue
        train = other + ext
        wins = pd.Series([max(CANDS, key=lambda c: cont[t][c][w]) for t in train for w in range(NWIN)])
        experts = [DEFAULT] + [c for c in wins.value_counts().index if c != DEFAULT][:K - 1]

        def xrow(t, w):
            g = np.array([cont[t][e][w] - cont[t][DEFAULT][w] for e in experts]) * 100
            return np.nan_to_num(np.concatenate([g, F[(t, w + 1)]]))

        X = np.array([xrow(t, w) for t in train for w in range(NWIN - 1)])
        Y = np.array([[(cont[t][e][w + 1] - cont[t][DEFAULT][w + 1]) * 100 for e in experts]
                      for t in train for w in range(NWIN - 1)])
        groups = np.array([t for t in train for w in range(NWIN - 1)])
        cv = {}
        for mname, mk in make_models().items():
            g = []
            for tt in np.unique(groups):
                m = groups == tt
                Pm = fit_k(mk, X[~m], Y[~m], X[m])
                g += [Y[i, j] for i, j in zip(np.flatnonzero(m), Pm.argmax(axis=1))]
            cv[mname] = float(np.mean(g))
        best = max(cv, key=cv.get)
        for t in test:
            pred = fit_k(make_models()[best], X, Y, np.array([xrow(t, w) for w in range(NWIN - 1)]))
            plan = [DEFAULT]
            for w in range(1, NWIN):
                cur = experts.index(plan[-1])
                score = pred[w - 1] - pred[w - 1][cur] - cost * (np.arange(len(experts)) != cur)
                plan.append(experts[int(np.argmax(score))] if score.max() > 0 else plan[-1])
            key = (t, ">".join(plan))
            if key not in plan_cache:
                if all(p == DEFAULT for p in plan):
                    plan_cache[key] = cont[t][DEFAULT]
                else:
                    if t not in ids_cache:
                        ids_cache[t] = read_records(P[t], W * NWIN)["id"].tolist()
                    plan_cache[key] = run_plan(lcs, ids_cache[t], int(rates.loc[t, "capacity"]), plan)
            hr = plan_cache[key]
            rows.append({"k": k, "draw": d, "trace": t, "model": best, "cv_train": cv[best], "cost": cost,
                         "plan": key[1], "switches": sum(plan[w] != plan[w - 1] for w in range(1, NWIN)),
                         "gain_rel": rel(hr, cont[t][DEFAULT], cont[t]["ARC"]),
                         "gain_pts": float(np.mean(np.asarray(hr)[1:] - cont[t][DEFAULT][1:]) * 100)})
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  k={k} draw {d}: model {best}, CV {cv[best]:+.2f} ({(time.time() - T0) / 60:.1f} min)", flush=True)

    r = pd.DataFrame(rows)
    L = [f"LEARNING CURVE, cache {a.fraction:.0%}: learned switcher (exact/h1) tested on the 17 CloudPhysics traces, "
         f"trained on 21 Alibaba/Meta/MSR traces plus k extra CloudPhysics traces ({a.draws} random draws for "
         f"0<k<40); switching cost {cost:.2f} pts. Relative miss-ratio reduction vs ARC minus default S3-FIFO, "
         "windows 2-6, mean [95% CI over the 17 test traces, draws averaged per trace]"]
    for k in KS:
        g = r[r.k == k]
        per = g.groupby("trace").gain_rel.mean()
        m, lo, hi = boot(per.values)
        L.append(f"  k={k:>2}: {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]  hit-rate pts {g.groupby('trace').gain_pts.mean().mean():+.2f}"
                 f"  CV on train {g.groupby('draw').cv_train.first().mean():+.2f}  switches {g.switches.mean():.2f}"
                 f"  better/worse than default {int((per > 1e-9).sum())}/{int((per < -1e-9).sum())}")
    m0 = r[r.k == 0].set_index("trace").gain_rel
    m40 = r[r.k == KS[-1]].set_index("trace").gain_rel
    m, lo, hi = boot((m40 - m0.reindex(m40.index)).values)
    L.append(f"  k={KS[-1]} minus k=0: {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace")
    mr = [rel([mg.loc[t, f"margin_w{w + 1}"] for w in range(NWIN)], cont[t][DEFAULT], cont[t]["ARC"]) for t in test]
    m, lo, hi = boot(np.array(mr))
    L.append(f"  reference, margin rule on the same 17 traces (no extra data): {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"learning_curve_summary_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
