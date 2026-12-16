"""Do leads decay geometrically? The check behind the break-even rule.

The break-even rule values a lead L as L * rho / (1 - rho), which assumes the lead k windows later is rho^k * L. On
all traces of native_rates_master.csv, for k = 1..4, the slope (through the origin) of the leader's lead k windows
later on its lead in the window where it led, per cache size, next to rho^k with rho the k = 1 slope.

  python scripts/lead_decay.py --out results/real
"""
import argparse
import os

import numpy as np
import pandas as pd

DEFAULT = "S3FIFO(s=0.1,t=2)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.out, "native_rates_master.csv"))
    L = ["LEAD DECAY (fixed library, all traces): slope through the origin of the leader's lead k windows later on its "
         "lead when it led, vs rho^k from k = 1"]
    for f in (0.01, 0.05, 0.1):
        xs = {k: ([], []) for k in range(1, 5)}
        for _, g in df[np.isclose(df["size"], f)].groupby("trace"):
            nw = int(g.nwin.iloc[0])
            R = g.set_index("cand")[[f"w{w + 1}" for w in range(nw)]].astype(float)
            if DEFAULT not in R.index or len(R) < 17:
                continue
            d = R.loc[DEFAULT].values
            for w in range(nw):
                b = R.iloc[:, w].idxmax()
                if b == DEFAULT:
                    continue
                for k in range(1, 5):
                    if w + k < nw:
                        xs[k][0].append((R.loc[b].iloc[w] - d[w]) * 100)
                        xs[k][1].append((R.loc[b].iloc[w + k] - d[w + k]) * 100)
        sl = {k: float(np.dot(x, y) / np.dot(x, x)) for k, (x, y) in xs.items()}
        rho = sl[1]
        L.append(f"  cache {f:.0%}: " + " | ".join(f"k={k} {sl[k]:.2f} (rho^k {rho ** k:.2f})" for k in range(1, 5)))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.out, "lead_decay.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
