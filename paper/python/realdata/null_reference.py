"""No-cluster reference distribution of J(K) for each data set: SSMD k-means (same algorithm, starts and refinement as
analysis.py) on N(0, I_p) data with the data set's own n and p; 100 simulated data sets for the DNA methylation data
and 60 for the others.  Because the procedure is affine invariant, N(0, I_p) data suffice.  The run is resumable.

Usage:  python null_reference.py [names...] [--jobs J]      -> results/null_<tag>.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from config import SETS, N_INIT, load, results_path
from ssmdkmeans import core as M


def one(n, p, b, kmax):
    seed = 30_000_000 + 1000 * b + n + p
    Z = M.whiten(np.random.default_rng(seed).standard_normal((n, p)))
    row = dict(n=n, p=p, b=b)
    for K in range(2, kmax + 1):
        row[f"J_{K}"] = M.maxssmd_kmeans(Z, K, seed=seed, n_init=N_INIT, Xs=M.start_frames(Z, K), refine=True)[1]
    return row


def run(name, jobs=-1):
    cfg = SETS[name]; X, _ = load(name); n, p = X.shape; f = results_path(name, "null", "csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["b"])
    todo = [b for b in range(cfg["B"]) if b not in set(old["b"])]
    rows = Parallel(n_jobs=jobs)(delayed(one)(n, p, b, cfg["kmax"]) for b in todo)
    new = pd.concat([old, pd.DataFrame(rows)]).sort_values("b") if rows else old
    new.to_csv(f, index=False)
    J = new[[c for c in new.columns if c.startswith("J_")]].replace(-np.inf, np.nan).max(1)
    print(f"{name}: {len(new)} data sets; 95th percentile of max_K J(K) = {np.nanquantile(J, 0.95):.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]; jobs = -1
    if "--jobs" in a:
        i = a.index("--jobs"); jobs = int(a[i + 1]); a = a[:i] + a[i + 2:]
    for nm in (a or list(SETS)):
        run(nm, jobs)
