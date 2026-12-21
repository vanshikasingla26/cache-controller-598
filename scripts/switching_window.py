"""Does the decision window length matter for whole-policy switching? The persistence rule (frozen settings) with
windows of 250k, 500k and 1M requests on the 92 new traces, from the runs already on disk
(confirm_new_traces_raw_sens_w250k.csv, confirm_new_traces_raw_new_libmaster.csv, confirm_new_traces_raw_sens_w1m.csv).
Like scripts/adaptive_window.py, every gain is computed over requests 1M to the end of the replay so the window
lengths cover the same requests, with ARC's misses over those requests from the 500k run.
Gain over default S3-FIFO in % of ARC's misses. Output: results/real/switching_window.txt

  python scripts/switching_window.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.policy_selection_headroom import boot  # noqa: E402

R = "results/real"
FILES = {250000: "confirm_new_traces_raw_sens_w250k.csv", 500000: "confirm_new_traces_raw_new_libmaster.csv",
         1000000: "confirm_new_traces_raw_sens_w1m.csv"}


def miss(r, k, skip):
    v = [r[f"{k}_w{w + 1}"] for w in range(skip, int(r.nwin))]
    return float(np.mean([1 - x for x in v if pd.notna(x)]))


def main():
    d = {w: pd.read_csv(os.path.join(R, f)).set_index(["trace", "size"]) for w, f in FILES.items()}
    base = d[500000]
    L = ["Persistence rule (frozen settings) with different decision windows, new traces. Gain over default S3-FIFO",
         "over requests 1M..end, % of ARC's misses over the same requests: mean [95% CI] | better/worse | switches"]
    for size in sorted(base.index.get_level_values(1).unique()):
        line = [f"  cache {size:.0%}:"]
        for win, df in d.items():
            g, sw = [], []
            for k in df.index:
                if k[1] != size or k not in base.index:
                    continue
                r, b = df.loc[k], base.loc[k]
                arc = miss(b, "ARC", 2)
                skip = 1000000 // win
                g.append((miss(r, "default", skip) - miss(r, "persist_s5", skip)) / arc * 100)
                sw.append(r.persist_s5_switches)
            m, lo, hi = boot(np.array(g))
            line.append(f"{win // 1000}k {m:+.2f} [{lo:+.2f}, {hi:+.2f}] {sum(x > 1e-9 for x in g)}/{sum(x < -1e-9 for x in g)} "
                        f"sw {np.mean(sw):.1f}")
        L.append("  ".join(line))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "switching_window.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
