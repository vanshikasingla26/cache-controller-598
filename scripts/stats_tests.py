"""Significance tests for every rule against default S3-FIFO, with a correction for the number of comparisons.

For each rule and cache size the per-trace gain over default S3-FIFO (relative miss-ratio reduction vs ARC,
windows 2-6, same metric as everywhere else) is tested two ways, both paired by trace:
  sign-flip permutation test of the mean (100k random sign flips, two-sided)
  Wilcoxon signed-rank test (two-sided; traces with no difference dropped), which is not driven by one trace
Holm's step-down correction is applied across all rules x cache sizes (13 x 3 = 39) in the table (the family of claims the
report makes). A claim is called significant when its Holm-adjusted permutation p-value is below 0.05.

  python scripts/stats_tests.py --out results/real
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DEFAULT = "S3FIFO(s=0.1,t=2)"
NWIN = 6


def gains(base_rows, get):
    out = {}
    for t, r in base_rows.iterrows():
        base = np.array([r[f"cont_{DEFAULT}_w{w}"] for w in range(2, NWIN + 1)])
        arc = np.array([r[f"cont_ARC_w{w}"] for w in range(2, NWIN + 1)])
        v = np.asarray(get(t), float)[1:]
        out[t] = (np.mean(1 - base) - np.mean(1 - v)) / np.mean(1 - arc) * 100
    return pd.Series(out)


def perm_p(x, n=100_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(x)))
    return (np.sum(np.abs((signs * x).mean(axis=1)) >= obs - 1e-12) + 1) / (n + 1)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    gate = pd.read_csv(os.path.join(o, "gate_switcher_raw_avg.csv"))
    rows = []
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace")
        sfx = "" if fr == "0.1" else f"_f{fr}"
        v2 = pd.read_csv(os.path.join(o, f"switcher_v2_raw{sfx}_avg.csv"))
        sr = pd.read_csv(os.path.join(o, f"sampled_rules_raw_f{fr}.csv")).set_index("trace")
        sr5 = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_f{fr}.csv")).set_index("trace")
        sr56 = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_k6_f{fr}.csv")).set_index("trace")
        g = gate[np.isclose(gate["size"], float(fr))].set_index("trace")
        W = lambda df, t, p: [df.loc[t, f"{p}_w{w}"] for w in range(1, NWIN + 1)]  # noqa: E731
        lv = lambda var: (lambda t: v2[(v2.trace == t) & (v2.variant == var)][[f"w{w}" for w in range(1, NWIN + 1)]].values[0])  # noqa: E731
        rules = {
            "exact: re-tune S3-FIFO": lambda t: W(tune, t, "retune"),
            "exact: follow the winner": lambda t: W(tune, t, "hybrid"),
            "exact: margin rule": lambda t: W(mg, t, "margin"),
            "exact: switch-or-stay classifier": lambda t: W(g, t, "gate_same"),
            "exact: learned switcher": lv("exact_h1"),
            "1% shadows: re-tune S3-FIFO": lambda t: W(sr, t, "retune"),
            "1% shadows: follow the winner": lambda t: W(sr, t, "follow"),
            "1% shadows: margin rule": lambda t: W(sr, t, "margin"),
            "1% shadows: learned switcher": lv("mini1_h1"),
            "5% shadows: re-tune S3-FIFO": lambda t: W(sr5, t, "retune"),
            "5% shadows: follow the winner": lambda t: W(sr5, t, "follow"),
            "5% shadows: margin rule": lambda t: W(sr5, t, "margin"),
            "5% shadows, 6 cands: margin rule": lambda t: W(sr56, t, "margin"),
        }
        for name, get in rules.items():
            x = gains(tune, get)
            nz = x[np.abs(x) > 1e-9]
            rows.append({"fraction": float(fr), "rule": name, "mean": x.mean(), "median": x.median(),
                         "better": int((x > 1e-9).sum()), "worse": int((x < -1e-9).sum()),
                         "p_perm": perm_p(x.values), "p_wilcoxon": wilcoxon(nz.values).pvalue if len(nz) >= 5 else np.nan,
                         "p_perm_wo_prxy0": perm_p(x.drop("msr:prxy_0").values)})
    d = pd.DataFrame(rows)
    d["p_perm_holm"] = holm(d.p_perm.values)
    d["p_wilcoxon_holm"] = holm(d.p_wilcoxon.fillna(1).values)
    d["p_wo_prxy0_holm"] = holm(d.p_perm_wo_prxy0.values)
    d.to_csv(os.path.join(o, "stats_tests.csv"), index=False)
    L = [f"PAIRED TESTS vs default S3-FIFO, 38 traces, {len(d)} comparisons, Holm-adjusted p-values "
         "(permutation test of the mean | Wilcoxon signed-rank | permutation without msr:prxy_0)"]
    for _, r in d.iterrows():
        star = " *" if r.p_perm_holm < 0.05 else ""
        L.append(f"  {r.fraction:.0%}  {r.rule:<34} mean {r['mean']:+.2f}% median {r['median']:+.2f}  {r.better}/{r.worse}  "
                 f"p {r.p_perm:.4f} -> {r.p_perm_holm:.3f} | wilcoxon {r.p_wilcoxon:.4f} -> {r.p_wilcoxon_holm:.3f} | "
                 f"w/o prxy_0 {r.p_perm_wo_prxy0:.4f} -> {r.p_wo_prxy0_holm:.3f}{star}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "stats_tests_summary.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
