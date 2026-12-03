"""Run the simulation study (Section 3; Supplementary Sections S1-S5).

    python run_sim.py core   [jobs]      # 162 settings x 50 replicates -> results/core.jsonl
    python run_sim.py sens   [jobs]      # 8 sensitivity scenarios x 100 -> results/sens.jsonl
    python run_sim.py nullsc [jobs]      # null scenarios (n = 300, p = 5), 2 x 100 -> results/nullsc.jsonl
    python run_sim.py nullref [jobs]     # no-cluster reference of J(K), 200 data sets per (n, p) -> results/nullref.jsonl
    python run_sim.py table1 [jobs]      # Table 1: J(K) with three true clusters (100 data sets) -> results/table1.jsonl

Every data set has its own fixed seed, and finished data sets are skipped on a rerun, so a run can be interrupted
and resumed.  Run with OMP_NUM_THREADS=1.
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score, calinski_harabasz_score
from ssmdkmeans import core as C, rules as R
import datagen as G

KMAX = 8
N_INIT = 3          # k-means++ starts per coordinate system: 4 x 3 = 12 starts (Table S1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def ssmd_path(X, seed, kmax=KMAX, n_init=N_INIT):
    """SSMD k-means for K = 2..kmax: J(K) and labels (Steps 1-8; greedy refinement included)."""
    Xw = C.whiten(X); J, L = {}, {}
    for K in range(2, kmax + 1):
        if len(X) < K * (X.shape[1] + 1):
            J[K], L[K] = -np.inf, None; continue
        lab, j = C.maxssmd_kmeans(Xw, K, seed=seed, n_init=n_init, Xs=C.start_frames(Xw, K), refine=True)
        J[K], L[K] = j, lab
    return Xw, J, L


def khat_threshold(J, c=3.0):
    ok = [K for K, v in J.items() if np.isfinite(v) and v >= c]
    return max(ok) if ok else 1


def analyse(X, y, seed, Ktrue, mask=None):
    """All methods and rules on one data set.  mask: observations on which the ARI is computed (outliers)."""
    m = np.ones(len(y), bool) if mask is None else mask
    A = lambda lab: float(ari(y[m], np.asarray(lab)[m])) if lab is not None else 0.0
    rec = {}
    # ---- k-means on the raw data, K = 1..KMAX (Path 1 at the true K; elbow, silhouette, CH, gap)
    KS = range(1, KMAX + 1)
    fits = {K: R.km(X, K, n_init=10, seed=seed) for K in KS}
    Xs = (X - X.mean(0)) / X.std(0)
    # ---- Path 1 at the true K
    g = {K: R.gmm(X, K, n_init=2, seed=seed) for K in KS}
    Xw, J, L = ssmd_path(X, seed)
    if Ktrue > 1:                       # Path 1 is not defined for the null scenarios (K = 1)
        rec["ARI_KM"] = A(fits[Ktrue].labels_)
        rec["ARI_KMstd"] = A(R.km(Xs, Ktrue, n_init=10, seed=seed).labels_)
        rec["ARI_LDAKM"] = A(R.lda_kmeans(X, Ktrue, fits[Ktrue].labels_, seed=seed))
        rec["ARI_GMM"] = A(g[Ktrue].predict(X))
        rec["ARI_SSMD"] = A(L[Ktrue])
    # ---- Path 2: rules
    kh = {}
    kh["Elbow"] = R.kneedle(list(KS), [fits[K].inertia_ for K in KS])
    kh["Silhouette"] = max(range(2, KMAX + 1), key=lambda K: silhouette_score(X, fits[K].labels_))
    kh["CH"] = max(range(2, KMAX + 1), key=lambda K: calinski_harabasz_score(X, fits[K].labels_))
    kh["Gap"] = R.gap_statistic(X, list(KS), B=10, seed=seed, n_init=3,
                                W=np.log([fits[K].inertia_ for K in KS]))
    kh["BIC"] = min(KS, key=lambda K: g[K].bic(X))
    kh["J3"] = khat_threshold(J)
    rec["khat"] = kh
    lab_at = {"Elbow": lambda K: fits[K].labels_, "Silhouette": lambda K: fits[K].labels_, "CH": lambda K: fits[K].labels_,
              "Gap": lambda K: fits[K].labels_, "BIC": lambda K: g[K].predict(X), "J3": lambda K: L[K]}
    rec["E2E"] = {r: (A(lab_at[r](k)) if k > 1 else 0.0) for r, k in kh.items()}
    rec["J"] = {str(K): (float(v) if np.isfinite(v) else None) for K, v in J.items()}
    return rec


# ----------------------------------------------------------------------------- jobs
def job_core(i, rep):
    s = G.settings()[i]; X, y, pmin = G.core_data(s, rep)
    t = time.time(); rec = analyse(X, y, seed=1000 * i + rep, Ktrue=s["K"])
    return dict(setting=i, rep=rep, **s, pop_min_ssmd=pmin, secs=round(time.time() - t, 1), **rec)


def job_sens(sc, rep):
    X, y, inl = G.sens_data(sc, rep)
    rec = analyse(X, y, seed=5000 + 1000 * G.SENS.index(sc) + rep, Ktrue=3, mask=inl)
    return dict(scenario=sc, rep=rep, **rec)


def job_nullsc(kind, rep):
    X = G.null_data(kind, rep)
    rec = analyse(X, np.zeros(len(X), int), seed=90000 + 1000 * ("spherical", "correlated").index(kind) + rep, Ktrue=1)
    return dict(kind=kind, rep=rep, khat=rec["khat"], J=rec["J"])


NULLREF = [(n, p) for n in (200, 300, 500) for p in (2, 5, 10)] + [(300, 25)]


def job_nullref(n, p, b):
    Z = np.random.default_rng([20260404, n, p, b]).standard_normal((n, p))
    _, J, _ = ssmd_path(Z, seed=b)
    return dict(n=n, p=p, b=b, J={str(K): (float(v) if np.isfinite(v) else None) for K, v in J.items()})


def job_table1(b):
    s = dict(K=3, p=5, sep="sep", cov="S2", bal="bal")
    rng = np.random.default_rng([20260505, b])
    covs = G.covariances(3, 5, "S2", rng); mu = G.scaled_means(3, 5, "sep", covs, rng)
    X, y = G.draw(mu, covs, G.sizes_for(3, "bal"), rng)
    _, J, L = ssmd_path(X, seed=b)
    return dict(b=b, J={str(K): float(v) for K, v in J.items()}, khat=khat_threshold(J))


def _done(path, keys):
    if not os.path.exists(path):
        return set()
    return {tuple(json.loads(l)[k] for k in keys) for l in open(path)}


def run(kind, jobs):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{kind}.jsonl")
    if kind == "core":
        keys, todo, f = ("setting", "rep"), [(i, r) for r in range(50) for i in range(162)], job_core
    elif kind == "sens":
        keys, todo, f = ("scenario", "rep"), [(s, r) for r in range(100) for s in G.SENS], job_sens
    elif kind == "nullsc":
        keys, todo, f = ("kind", "rep"), [(k, r) for r in range(100) for k in ("spherical", "correlated")], job_nullsc
    elif kind == "nullref":
        keys, todo, f = ("n", "p", "b"), [(n, p, b) for b in range(200) for n, p in NULLREF], job_nullref
    elif kind == "table1":
        keys, todo, f = ("b",), [(b,) for b in range(100)], job_table1
    else:
        raise SystemExit(__doc__)
    done = _done(path, keys)
    todo = [t for t in todo if tuple(t) not in done]
    print(f"{kind}: {len(todo)} data sets to run", flush=True)
    with open(path, "a") as fh:
        for rec in Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(delayed(f)(*t) for t in todo):
            fh.write(json.dumps(rec) + "\n"); fh.flush()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "", int(sys.argv[2]) if len(sys.argv) > 2 else -1)
