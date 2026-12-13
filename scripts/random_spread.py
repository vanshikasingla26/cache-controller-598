"""How much do plans that use a randomized policy (CACHEUS, LHD, LeCaR) vary from run to run?

Every plan that uses CACHEUS, LHD or LeCaR is reported as the mean of 5 executions. The online prototype
(online_controller.py) runs each plan once, and on msr:prxy_0 its single CACHEUS run landed far from the 5-run mean.
Here every margin-rule plan with a randomized policy (exact decisions from margin_switcher_raw_avg and 5%-shadow
decisions from sampled_rules_raw_r0.05, all three cache sizes) is executed RUNS times. Reported per plan: the mean
hit rate over windows 2-6 for each run, as min / median / max / sd, the 5-run value used in the study, and the gain
over default S3-FIFO in each case.

  python -u scripts/random_spread.py --runs 20 --out results/real
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shiftcache.realdata import read_records  # noqa: E402
from scripts.s3fifo_tuning import NWIN, W, run_plan  # noqa: E402
from scripts.cost_aware_switcher import DEFAULT, paths  # noqa: E402

RAND = ("Cacheus", "LHD", "LeCaR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    import libcachesim as lcs
    o, P = a.out, paths()
    todo = []
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        for lab, fn, pcol, vcol in (("exact", f"margin_switcher_raw_avg_f{fr}.csv", "plan", "margin_w"),
                                    ("shadow5", f"sampled_rules_raw_r0.05_f{fr}.csv", "margin_plan", "margin_w")):
            d = pd.read_csv(os.path.join(o, fn)).set_index("trace")
            for t, r in d.iterrows():
                if any(p in RAND for p in r[pcol].split(">")):
                    todo.append({"size": fr, "decisions": lab, "trace": t, "plan": r[pcol],
                                 "capacity": int(tune.loc[t, "capacity"]),
                                 "study": np.mean([r[f"{vcol}{w + 1}"] for w in range(1, NWIN)]),
                                 "default": np.mean([tune.loc[t, f"cont_{DEFAULT}_w{w + 1}"] for w in range(1, NWIN)])})
    rawp = os.path.join(o, "random_spread_raw.csv")
    rows = pd.read_csv(rawp).to_dict("records") if os.path.exists(rawp) else []
    done = {(r["trace"], str(r["size"]), r["plan"]) for r in rows}
    todo.sort(key=lambda x: x["trace"])
    ids, cur, T0 = None, None, time.time()
    for x in todo:
        key = (x["trace"], x["size"], x["plan"])
        if key in done:
            continue
        if cur != x["trace"]:
            ids, cur = read_records(P[x["trace"]], W * NWIN)["id"].tolist(), x["trace"]
        runs = [float(np.mean(run_plan(lcs, ids, x["capacity"], x["plan"].split(">"))[1:])) for _ in range(a.runs)]
        rows.append({**x, **{f"run{i + 1}": v for i, v in enumerate(runs)}})
        done.add(key)
        pd.DataFrame(rows).to_csv(rawp, index=False)
        print(f"  {x['trace']} {x['size']} ({(time.time() - T0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    rc = [c for c in df.columns if c.startswith("run")]
    L = [f"RUN-TO-RUN SPREAD OF MARGIN-RULE PLANS THAT USE CACHEUS, LHD OR LECAR ({len(rc)} executions each). Mean "
         "hit rate over windows 2-6 minus default S3-FIFO, in hit-rate points: study value (mean of 5) | min / median "
         "/ max over runs | sd | share of runs that beat default"]
    for _, r in df.sort_values(["size", "decisions", "trace"]).iterrows():
        v = (r[rc].values.astype(float) - r["default"]) * 100
        L.append(f"  {float(r['size']):.0%} {r['decisions']:<7} {r['trace']:<22} {(r['study'] - r['default']) * 100:+6.2f} |"
                 f" {v.min():+6.2f} / {np.median(v):+6.2f} / {v.max():+6.2f} | sd {v.std(ddof=1):5.2f} | "
                 f"{(v > 0).mean():.0%}")
    sds = np.array([((r[rc].values.astype(float)) * 100).std(ddof=1) for _, r in df.iterrows()])
    L.append(f"  plans: {len(df)}; sd above 1 point: {int((sds > 1).sum())}; above 5 points: {int((sds > 5).sum())}; "
             f"median sd {np.median(sds):.2f} points")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "random_spread.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
