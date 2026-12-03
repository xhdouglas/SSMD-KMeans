"""SSMD k-means on a data matrix: one K, the path K = 2..K_max with the threshold rule, pairwise SSMD between clusters,
and the no-cluster reference distribution of J(K).

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import numpy as np
from . import core


def ssmd_kmeans(X, K, n_init=30, seed=1, refine=True):
    """SSMD k-means with K clusters on the data matrix X (n x p).

    n_init k-means++ starts are used in each of the four affine-invariant coordinate systems (120 starts by default),
    followed by the greedy single-observation refinement.  Returns (labels 0..K-1, J), where J is the minimum over
    pairs of clusters of the maximized SSMD.
    """
    Xw = core.whiten(np.asarray(X, float))
    return core.maxssmd_kmeans(Xw, K, seed=seed, n_init=n_init, Xs=core.start_frames(Xw, K), refine=refine)


def pairwise_ssmd(X, labels):
    """K x K matrix of the maximized SSMD between every pair of clusters (each cluster covariance shrunk toward the
    pooled within-cluster covariance, as for J)."""
    X = np.asarray(X, float)
    u, lab = np.unique(labels, return_inverse=True)
    K = len(u)
    sizes, means, covs = core.cluster_stats(X, lab, K)
    return core.pairwise_maxssmd(means, core.reg_cov(covs, sizes, X.shape[1]))[0]


def ssmd_path(X, K_max=8, c=3.0, n_init=30, seed=1, refine=True, verbose=False):
    """SSMD k-means for K = 2..K_max and the threshold rule (Path 2): K-hat = max{K : J(K) >= c}, and K-hat = 1
    (no subgroups) if no K qualifies.  K is skipped (J = -inf) when n < K (p + 1).

    Returns dict(J={K: J(K)}, K_hat, labels={K: labels 0..K-1 or None}).
    """
    X = np.asarray(X, float)
    Xw = core.whiten(X)
    J, L = {}, {}
    for K in range(2, K_max + 1):
        if len(X) < K * (X.shape[1] + 1):
            J[K], L[K] = -np.inf, None
            continue
        L[K], J[K] = core.maxssmd_kmeans(Xw, K, seed=seed, n_init=n_init, Xs=core.start_frames(Xw, K), refine=refine)
        if verbose:
            print(f"  K = {K}: J(K) = {J[K]:.3f}", flush=True)
    ok = [K for K, v in J.items() if np.isfinite(v) and v >= c]
    return dict(J=J, K_hat=max(ok) if ok else 1, labels=L)


def _null_one(n, p, K_max, n_init, s):
    Z = np.random.default_rng(s).standard_normal((n, p))
    J = ssmd_path(Z, K_max, n_init=n_init, seed=s)["J"]
    return [J[K] for K in range(2, K_max + 1)]


def null_reference(n, p, K_max=8, B=60, n_init=30, seed=30_000_000, n_jobs=1):
    """No-cluster reference distribution of J(K): SSMD k-means (same algorithm and starts) on B data sets of
    N(0, I_p) data with n observations.  Because SSMD k-means is affine invariant, N(0, I_p) data represent every
    single multivariate normal population.  Returns a B x (K_max - 1) array (columns K = 2..K_max); the 95th
    percentile of its row maxima can be compared with the threshold c.  n_jobs > 1 (or -1) runs in parallel
    with joblib."""
    seeds = [seed + 1000 * b + n + p for b in range(B)]
    if n_jobs == 1:
        rows = [_null_one(n, p, K_max, n_init, s) for s in seeds]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs)(delayed(_null_one)(n, p, K_max, n_init, s) for s in seeds)
    return np.array(rows, float).reshape(B, K_max - 1)
