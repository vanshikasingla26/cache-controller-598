"""Two checks on the 92 new traces, from runs already on disk.

1. Our C S3-FIFO (native/adaptive_s3fifo.c, --static 0.1 2) against libCacheSim's S3-FIFO with the same
   setting: per-window hit-rate differences over every window of every trace and cache size.
2. SIEVE and W-TinyLFU run on their own, scored like every other method: miss-ratio reduction over the
   default S3-FIFO, as % of ARC's misses, windows 2..n, mean over traces with a bootstrap 95% CI.

Inputs: results/real/native_rates_master.csv (libCacheSim, fixed library) and
results/real/adaptive_s3fifo_test_raw_wide.csv (our C S3-FIFO). Output: results/real/standalone_and_check.txt
"""
import os
import numpy as np
import pandas as pd

R = "results/real"


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def wins(row, nwin, prefix=""):
    return np.array([row[f"{prefix}w{i}"] for i in range(1, nwin + 1)], float)


def main():
    rates = pd.read_csv(os.path.join(R, "native_rates_master.csv"))
    rates = rates[rates.set == "new"]
    out = []
    lib = rates[rates.cand == "S3FIFO(s=0.1,t=2)"].set_index(["trace", "size"])
    for fn, label in [("adaptive_s3fifo_test_raw_wide.csv", "first version"),
                      ("adaptive_s3fifo_test_raw_wide_lcs.csv", "with libCacheSim's warm-up, ghost and eviction order (--compat 7)")]:
        if os.path.exists(os.path.join(R, fn)):
            check(pd.read_csv(os.path.join(R, fn)), lib, label, out)
    standalone(rates, out)
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(R, "standalone_and_check.txt"), "w") as f:
        f.write(txt + "\n")


def check(own, lib, label, out):
    own["key"] = own.trace.map(lambda p: os.path.basename(os.path.dirname(p)) + ":" +
                               os.path.basename(p).split(".")[0])
    d_all, d_trace, n = [], [], 0
    for _, o in own.iterrows():
        k = (o.key, o["size"])
        if k not in lib.index:
            continue
        L = lib.loc[k]
        nw = int(min(o.nwin, L.nwin))
        a = wins(o, nw, "static_")
        b = wins(L, nw)
        d_all.extend(a - b)
        d_trace.append(abs(a[1:].mean() - b[1:].mean()))
        n += 1
    d_all, d_trace = np.abs(np.array(d_all)), np.array(d_trace)
    out.append(f"C S3-FIFO, {label}, vs libCacheSim S3-FIFO (s=0.1, t=2), new traces: {n} trace-sizes, {len(d_all)} windows")
    out.append(f"  per-window |hit-rate difference|: median {np.median(d_all)*100:.3f}, "
               f"95th pct {np.percentile(d_all, 95)*100:.3f}, max {d_all.max()*100:.3f} points")
    out.append(f"  per-trace mean over windows 2..n: median {np.median(d_trace)*100:.3f}, "
               f"max {d_trace.max()*100:.3f} points; over 1 point on {(d_trace > 0.01).sum()}")
    out.append("")


def standalone(rates, out):
    out.append("Standalone policies vs default S3-FIFO, new traces (% of ARC's misses, windows 2..n)")
    piv = {c: rates[rates.cand == c].set_index(["trace", "size"]) for c in
           ["S3FIFO(s=0.1,t=2)", "ARC", "Sieve", "WTinyLFU"]}
    for size in sorted(rates["size"].unique()):
        line = [f"  {size*100:g}%:"]
        for c in ["Sieve", "WTinyLFU", "ARC"]:
            g = []
            for k in piv[c].index:
                if k[1] != size:
                    continue
                nw = int(piv[c].loc[k].nwin)
                hd, ha, hx = (wins(piv[x].loc[k], nw)[1:].mean() for x in ["S3FIFO(s=0.1,t=2)", "ARC", c])
                g.append(((1 - hd) - (1 - hx)) / (1 - ha) * 100)
            m, lo, hi = boot(g)
            better = sum(x > 0 for x in g)
            line.append(f"{c} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] better {better}/{len(g)}")
        out.append("  ".join(line))


if __name__ == "__main__":
    main()
