"""Where the margin rule loses: an exact split of its result into choice and switching parts.

For each trace and each window w = 2..6, the executed hit rate of the margin rule minus default S3-FIFO splits into
  choice     cont[chosen](w) - cont[default](w)     was the chosen policy better than the default in this window,
                                                     if it had been running all along (exact per-window rates)
  switching  exec(w) - cont[chosen](w)              what the switch itself cost: the warm-up after a switch and
                                                     the cold blocks carried over (zero long after the last switch)
The two parts add up to the executed result. Choice is split again by window:
  kept       windows where the plan did not change at the start of the window
  switched   windows that start with a switch (the lead seen in w-1 is tested in w)
For shadow decisions, a switch window is also tagged as a shadow misranking when the exact rates of window w-1 would
not have made the same switch (the exact best differs, or its exact lead is under the margin).

Run for the executed plans in margin_switcher_raw_avg (exact decisions) and sampled_rules_raw_r0.05 (5% shadows).
Outputs per cache size: failure_analysis_f{fr}.csv (one row per trace and decision source) and failure_analysis.txt.

  python scripts/failure_analysis.py --out results/real
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.s3fifo_tuning import NWIN  # noqa: E402
from scripts.cost_aware_switcher import CANDS, DEFAULT  # noqa: E402

OUTLIER = "msr:prxy_0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    L = ["FAILURE ANALYSIS OF THE MARGIN RULE: executed hit rate minus default S3-FIFO, windows 2-6, split into choice "
         "and switching parts (hit-rate points, mean over windows, summed over traces unless stated)."]
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        traces = list(tune.index)
        cont = {t: {c: np.array([tune.loc[t, f"cont_{c}_w{w + 1}"] for w in range(NWIN)]) for c in CANDS}
                for t in traces}
        mg = pd.read_csv(os.path.join(o, f"margin_switcher_raw_avg_f{fr}.csv")).set_index("trace")
        sr = pd.read_csv(os.path.join(o, f"sampled_rules_raw_r0.05_f{fr}.csv")).set_index("trace")
        rows = []
        for lab, df, pcol, vcol, mcol in (("exact", mg, "plan", "margin_w", "margin_m"),
                                          ("shadow5", sr, "margin_plan", "margin_w", "margin_m")):
            for t in traces:
                plan = df.loc[t, pcol].split(">")
                ex = np.array([df.loc[t, f"{vcol}{w + 1}"] for w in range(NWIN)])
                m = float(df.loc[t, mcol]) if mcol in df.columns else np.nan
                r = {"trace": t, "decisions": lab, "switches": 0, "choice_kept": 0.0, "choice_switched": 0.0,
                     "switching": 0.0, "bad_switches": 0, "misranked_switches": 0}
                for w in range(1, NWIN):
                    c = plan[w]
                    ch = cont[t][c][w] - cont[t][DEFAULT][w]
                    r["switching"] += ex[w] - cont[t][c][w]
                    if c != plan[w - 1]:
                        r["switches"] += 1
                        r["choice_switched"] += ch
                        # a switch is "bad" if the new policy did worse in window w than the one it replaced
                        if cont[t][c][w] < cont[t][plan[w - 1]][w]:
                            r["bad_switches"] += 1
                        if lab == "shadow5":
                            best = max(CANDS, key=lambda k: cont[t][k][w - 1])
                            lead = (cont[t][best][w - 1] - cont[t][plan[w - 1]][w - 1]) * 100
                            if best != c or not lead > m:
                                r["misranked_switches"] += 1
                    else:
                        r["choice_kept"] += ch
                for k in ("choice_kept", "choice_switched", "switching"):
                    r[k] = r[k] / (NWIN - 1) * 100
                r["total"] = r["choice_kept"] + r["choice_switched"] + r["switching"]
                r["check"] = np.mean(ex[1:] - cont[t][DEFAULT][1:]) * 100
                rows.append(r)
        out = pd.DataFrame(rows)
        assert np.allclose(out.total, out.check, atol=1e-9)
        out.drop(columns="check").to_csv(os.path.join(o, f"failure_analysis_f{fr}.csv"), index=False)
        L.append(f"\ncache {float(fr):.0%}")
        for lab in ("exact", "shadow5"):
            d = out[out.decisions == lab]
            lose = d[d.total < -1e-9]
            L.append(f"  {lab}: mean {d.total.mean():+.3f} pts = choice in kept windows {d.choice_kept.mean():+.3f} "
                     f"+ choice in switch windows {d.choice_switched.mean():+.3f} + switching {d.switching.mean():+.3f}"
                     f" | switches {int(d.switches.sum())}, of which the new policy was worse in its first window: "
                     f"{int(d.bad_switches.sum())}" + (f", misranked by the shadows: {int(d.misranked_switches.sum())}"
                                                       if lab == "shadow5" else ""))
            L.append(f"    losing traces {len(lose)}/38, their total {lose.total.sum():+.2f} pts (choice kept "
                     f"{lose.choice_kept.sum():+.2f}, choice switched {lose.choice_switched.sum():+.2f}, switching "
                     f"{lose.switching.sum():+.2f})")
            for _, r in lose.sort_values("total").head(5).iterrows():
                L.append(f"      {r.trace:<14} {r.total:+.3f} (kept {r.choice_kept:+.3f}, switched "
                         f"{r.choice_switched:+.3f}, switching {r.switching:+.3f}, switches {int(r.switches)})")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "failure_analysis.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
