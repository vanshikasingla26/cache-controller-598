"""Replication on 40 fresh CloudPhysics traces (w60-w99), protocol fixed before running.

These traces were never used as test traces: they were only training data for the learning curve. Everything
about the controller is fixed by the leave-one-source-out fold that holds out CloudPhysics, i.e. trained only on
the 21 Alibaba, Meta and MSR traces of the main study, exactly as the main study did for CloudPhysics:
  switching cost        measured carry cost on the 21 training traces (switching_raw_avg), clamped at 0
  margin rule (exact)   margin from MARGINS maximizing the training score with exact per-window rates
  margin rule (5%)      same, deciding from 5%-sampled shadows of all 17 candidates
  margin rule (5%, 6)   same, only default S3-FIFO + the 5 most frequent training winners
  classifier            logistic switch-or-stay model trained on the training traces at the same cache size
                        (same inputs and procedure as gate_switcher.py, "gate_same")
Test traces: first 3M requests, six 500k windows, cache 1/5/10% of unique blocks; per-window rates of the 17
candidates from cp_extra_rates (randomized policies averaged over 5 continuous runs); shadows computed here with
switcher_v2.shadow_estimates. Plans executed with carry mechanics (run_plan); a plan that uses CACHEUS, LHD or
LeCaR is the mean of 5 executions. Metric: relative miss-ratio reduction vs ARC minus default S3-FIFO, windows 2-6.

PRIMARY CLAIMS (1% cache, gain over default S3-FIFO > 0), tested with a two-sided paired sign-flip permutation test
of the mean and Holm's correction over these three only:
  (1) margin rule with exact rates   (2) switch-or-stay classifier   (3) margin rule with 5%-sampled shadows
Everything else (5% and 10% caches, the six-candidate rule, re-tuning, medians) is reported as secondary.

  python -u scripts/replication.py --fraction 0.01 --data data/cp_extra --out results/real
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.policy_selection_headroom import boot  # noqa: E402
from scripts.s3fifo_tuning import NWIN, SETTINGS, W, run_plan  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT  # noqa: E402
from scripts.margin_switcher import MARGINS, plan_for  # noqa: E402
from scripts.sampled_rules import reactive  # noqa: E402
from scripts.stats_tests import perm_p, holm  # noqa: E402
from scripts.switcher_v2 import shadow_estimates  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--data", default="data/cp_extra")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    fr, o, f = f"{a.fraction:g}", a.out, a.fraction
    sfx = "" if fr == "0.1" else f"_f{fr}"
    # ---------------- training side: the 21 non-CloudPhysics traces of the main study
    tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
    sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
    est = pd.read_csv(os.path.join(o, f"shadow_estimates{sfx}.csv"))
    train = [t for t in tune.index if not t.startswith("cp:")]
    cont = {t: {c: np.array([tune.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS} for t in train}
    e5 = est[np.isclose(est.rate, 0.05)]
    mini = {t: {r["cand"]: np.array([r[f"w{w + 1}"] for w in range(NWIN)]) for _, r in e5[e5.trace == t].iterrows()}
            for t in train}
    feats = pd.concat([pd.read_csv(os.path.join(o, "selector_features.csv")),
                       pd.read_csv(os.path.join(o, "cp_extra_features.csv"))], ignore_index=True)
    fcols = [c for c in feats.columns if c not in ("trace", "split", "window", "feat_s")]
    F = {(r.trace, int(r.window)): np.nan_to_num(r[fcols].values.astype(float)) for _, r in feats.iterrows()}

    cs = []
    for t in train:
        plan = sw.loc[t, "plan"].split(">")
        cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
               for w in range(1, NWIN) if plan[w] != plan[w - 1]]
    cost = max(0.0, float(np.mean(cs)))

    def score(plans_of):
        return np.mean([np.mean([cont[t][p[w]][w] - cost * (p[w] != p[w - 1]) for w in range(1, NWIN)])
                        for t in train for p in [plans_of(t)]])
    m_exact = max(MARGINS, key=lambda m: (score(lambda t: plan_for(cont[t], m)), m))
    m_5 = max(MARGINS, key=lambda m: (score(lambda t: reactive(mini[t], CANDS, m)), m))
    wins = pd.Series([max(CANDS, key=lambda c: cont[t][c][w]) for t in train for w in range(NWIN)])
    pool6 = [DEFAULT] + [c for c in wins.value_counts().index if c != DEFAULT][:5]
    m_56 = max(MARGINS, key=lambda m: (score(lambda t: reactive(mini[t], pool6, m)), m))

    def xrow(c, t, w, cur, best):
        return np.concatenate([[(c[best][w - 1] - c[cur][w - 1]) * 100, (c[cur][w - 1] - c[DEFAULT][w - 1]) * 100,
                                (c[best][w - 1] - c[DEFAULT][w - 1]) * 100, np.log10(f), cost * 100], F[(t, w)]])
    X, y = [], []
    for t in train:
        c, cur = cont[t], DEFAULT
        for w in range(1, NWIN):
            best = max(CANDS, key=lambda k: c[k][w - 1])
            if best == cur:
                continue
            X.append(xrow(c, t, w, cur, best))
            y.append(int((c[best][w] - c[cur][w]) * 100 - cost * 100 > 0))
            cur = best
    gate = (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(np.array(X), np.array(y))
            if len(set(y)) > 1 else None)

    def gate_plan(c, t):
        plan = [DEFAULT]
        for w in range(1, NWIN):
            cur = plan[-1]
            best = max(CANDS, key=lambda k: c[k][w - 1])
            ok = best != cur and gate is not None and gate.predict_proba(xrow(c, t, w, cur, best)[None, :])[0, 1] > 0.5
            plan.append(best if ok else cur)
        return plan

    # ---------------- test side: the 40 fresh traces
    ext = pd.read_csv(os.path.join(o, f"cp_extra_rates_f{fr}.csv")).set_index("trace")
    shp = os.path.join(o, f"replication_shadows_f{fr}.csv")
    sh = pd.read_csv(shp) if os.path.exists(shp) else pd.DataFrame()
    rawp = os.path.join(o, f"replication_raw_f{fr}.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {r["trace"] for r in rows}
    files = {"cp:" + os.path.basename(p).split(".")[0]: p for p in glob.glob(os.path.join(a.data, "*.oracleGeneral.bin.zst"))}
    T0 = time.time()
    for t in sorted(ext.index):
        if t in done:
            continue
        ids = read_records(files[t], W * NWIN)["id"].tolist()
        cap = int(ext.loc[t, "capacity"])
        ct = {c: np.array([ext.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS}
        if sh.empty or t not in set(sh.trace):
            e, _, _ = shadow_estimates(lcs, ids, cap, 0.05)
            new = pd.DataFrame([{"trace": t, "rate": 0.05, "cand": c, **{f"w{w + 1}": e[c][w] for w in range(NWIN)}}
                                for c in CANDS])
            sh = pd.concat([sh, new], ignore_index=True)
            sh.to_csv(shp, index=False)
        g = sh[sh.trace == t]
        m5 = {r["cand"]: np.array([r[f"w{w + 1}"] for w in range(NWIN)]) for _, r in g.iterrows()}
        plans = {"margin_exact": plan_for(ct, m_exact), "classifier": gate_plan(ct, t),
                 "margin_5": reactive(m5, CANDS, m_5), "margin_5_k6": reactive(m5, pool6, m_56),
                 "retune_5": reactive(m5, list(SETTINGS)), "follow_5": reactive(m5, CANDS)}
        memo = {">".join([DEFAULT] * NWIN): ct[DEFAULT]}
        r = {"trace": t, "capacity": cap}
        for k, p in plans.items():
            key = ">".join(p)
            if key not in memo:
                n = a.runs if any(x in RAND for x in p) else 1
                memo[key] = np.mean([run_plan(lcs, ids, cap, p) for _ in range(n)], axis=0)
            r[f"{k}_plan"] = key
            r.update({f"{k}_w{w + 1}": memo[key][w] for w in range(NWIN)})
        r.update({f"{c}_w{w + 1}": ct[c][w] for c in (DEFAULT, "ARC") for w in range(NWIN)})
        rows.append(r)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {t} ({(time.time() - T0) / 60:.1f} min)", flush=True)

    d = pd.DataFrame(rows).set_index("trace")

    def gain(t, k):
        base = np.array([d.loc[t, f"{DEFAULT}_w{w}"] for w in range(2, NWIN + 1)])
        arc = np.array([d.loc[t, f"ARC_w{w}"] for w in range(2, NWIN + 1)])
        v = np.array([d.loc[t, f"{k}_w{w}"] for w in range(2, NWIN + 1)])
        return (np.mean(1 - base) - np.mean(1 - v)) / np.mean(1 - arc) * 100
    L = [f"REPLICATION on {len(d)} fresh CloudPhysics traces (w60-w99), cache {f:.0%}; trained on the 21 Alibaba/Meta/"
         f"MSR traces only. cost {cost * 100:.2f} pts, margins: exact {m_exact:g}, 5% {m_5:g}, 5%/6 cands {m_56:g}; "
         f"6 candidates {pool6}. Gain over default S3-FIFO in % of ARC's misses, windows 2-6"]
    ps = {}
    for k in ("margin_exact", "classifier", "margin_5", "margin_5_k6", "retune_5", "follow_5"):
        x = np.array([gain(t, k) for t in d.index])
        m, lo, hi = boot(x)
        ps[k] = perm_p(x)
        L.append(f"  {k:<13} {m:+.2f}% [{lo:+.2f}, {hi:+.2f}] median {np.median(x):+.2f} better/worse "
                 f"{int((x > 1e-9).sum())}/{int((x < -1e-9).sum())}  p {ps[k]:.4f}")
    if np.isclose(f, 0.01):
        adj = holm([ps["margin_exact"], ps["classifier"], ps["margin_5"]])
        L.append("  PRIMARY (Holm over 3): margin exact p=%.4f, classifier p=%.4f, margin 5%% p=%.4f" % tuple(adj))
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, f"replication_summary_f{fr}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
