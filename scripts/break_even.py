"""Break-even view of switching: how much of an observed lead is still there after the switch, against its cost.

At each window boundary, take the candidate that led in the window just finished and its lead over default S3-FIFO
(exact continuous hit rates, points). After a switch, what the controller gets is the lead the same candidate has in
the following windows; what it pays is the switching cost. Leads are binned, and for each bin we report the mean
realized lead in the next window and summed over the next 3 windows (or fewer at the end of a trace), next to the
mean switching cost measured in the main study (switching_raw_avg, same cache size). A bin where the realized lead
does not cover the cost is a bin where a switch loses on average, whatever the rule.

Data: the 38 traces over 3M requests (6 windows) and the 21 traces over 12M requests (24 windows).

  python scripts/break_even.py --out results/real
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.cost_aware_switcher import CANDS, DEFAULT  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
BINS = [0, 0.5, 1, 2, 4, 8, np.inf]


def events(rates, nw):
    out = []
    for w in range(1, nw):
        best = max(CANDS, key=lambda c: rates[c][w - 1])
        lead = (rates[best][w - 1] - rates[DEFAULT][w - 1]) * 100
        if best == DEFAULT:
            continue
        nxt = [(rates[best][v] - rates[DEFAULT][v]) * 100 for v in range(w, min(nw, w + 3))]
        out.append({"w": w, "lead": lead, "next1": nxt[0], "next3": sum(nxt), "n3": len(nxt)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    o = a.out
    long_raw = pd.read_csv(os.path.join(o, "longer_traces_raw.csv")).copy()
    L = ["BREAK-EVEN OF SWITCHING AWAY FROM DEFAULT S3-FIFO (exact rates, points of hit rate). Per bin of the lead seen "
         "in the last window: boundaries, mean realized lead of the same candidate in the next window and summed over "
         "the next 3 windows, share of boundaries where the next-window lead is below the mean switching cost."]
    rows = []
    for fr in ("0.01", "0.05", "0.1"):
        tune = pd.read_csv(os.path.join(o, f"s3fifo_tuning_raw_avg_f{fr}.csv")).set_index("trace")
        sw = pd.read_csv(os.path.join(o, f"switching_raw_avg_f{fr}.csv")).set_index("trace")
        cs = []
        for t in sw.index:
            plan = sw.loc[t, "plan"].split(">")
            cs += [sw.loc[t, f"cont_{plan[w]}_w{w + 1}"] - sw.loc[t, f"carry_w{w + 1}"]
                   for w in range(1, 6) if plan[w] != plan[w - 1]]
        cost = max(0.0, float(np.mean(cs))) * 100
        for name, src, nw, pre in (("3M, 6 windows", tune.reset_index().copy(), 6, "cont"),
                                   ("12M, 24 windows", long_raw[np.isclose(long_raw["size"], float(fr))], 24, "x")):
            ev = []
            for _, r in src.iterrows():
                rates = {c: np.array([r[f"{pre}_{c}_w{w + 1}"] for w in range(nw)]) for c in CANDS}
                ev += [{**e, "trace": r["trace"]} for e in events(rates, nw)]
            ev = pd.DataFrame(ev)
            ev["bin"] = pd.cut(ev.lead, BINS, right=False)
            L.append(f"\ncache {float(fr):.0%}, {name}: mean switching cost {cost:.2f} points, {len(ev)} boundaries")
            L.append("  lead seen       n    next window   next 3 windows   next window below cost")
            for b, g in ev.groupby("bin", observed=True):
                L.append(f"  [{b.left:g}, {b.right:g})".ljust(16) + f"{len(g):4d}   {g.next1.mean():+8.2f}     "
                         f"{g.next3.mean():+8.2f}          {(g.next1 < cost).mean():.0%}")
                rows.append({"size": fr, "data": name, "bin": str(b), "n": len(g), "next1": g.next1.mean(),
                             "next3": g.next3.mean(), "below_cost": (g.next1 < cost).mean(), "cost": cost})
            slope = np.polyfit(ev.lead, ev.next1, 1)[0]
            L.append(f"  slope of next-window lead on seen lead: {slope:.2f} (1 = the lead persists in full)")
    pd.DataFrame(rows).to_csv(os.path.join(o, "break_even.csv"), index=False)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(o, "break_even.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
