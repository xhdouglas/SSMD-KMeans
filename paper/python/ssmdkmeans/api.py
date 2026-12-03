"""Convenience functions: SSMD k-means on raw data, the threshold rule (Path 2) and the no-cluster reference."""
import numpy as np
from . import core


def ssmd_kmeans(X, K, n_init=30, seed=1, refine=True):
    """SSMD k-means with K clusters on the data matrix X (n x p).  n_init k-means++ starts in each of the four
    affine-invariant coordinate systems (120 starts by default).  Returns (labels 0..K-1, J)."""
    Xw = core.whiten(np.asarray(X, float))
    return core.maxssmd_kmeans(Xw, K, seed=seed, n_init=n_init, Xs=core.start_frames(Xw, K), refine=refine)


def pairwise_ssmd(X, labels):
    """K x K matrix of the maximized SSMD between every pair of clusters (covariances shrunk toward S_W, as for J)."""
    X = np.asarray(X, float); u, lab = np.unique(labels, return_inverse=True); K = len(u)
    sizes, means, covs = core.cluster_stats(X, lab, K)
    return core.pairwise_maxssmd(means, core.reg_cov(covs, sizes, X.shape[1]))[0]


def ssmd_path(X, K_max=8, c=3.0, n_init=30, seed=1, refine=True):
    """SSMD k-means for K = 2..K_max and the threshold rule K-hat = max{K : J(K) >= c} (K-hat = 1 if no K qualifies).
    Returns dict(J={K: J(K)}, K_hat, labels={K: labels})."""
    X = np.asarray(X, float); Xw = core.whiten(X); J, L = {}, {}
    for K in range(2, K_max + 1):
        if len(X) < K * (X.shape[1] + 1):
            J[K], L[K] = -np.inf, None; continue
        L[K], J[K] = core.maxssmd_kmeans(Xw, K, seed=seed, n_init=n_init, Xs=core.start_frames(Xw, K), refine=refine)
    ok = [K for K, v in J.items() if np.isfinite(v) and v >= c]
    return dict(J=J, K_hat=max(ok) if ok else 1, labels=L)


def null_reference(n, p, K_max=8, B=60, n_init=30, seed=30_000_000):
    """No-cluster reference distribution of J(K): SSMD k-means on B data sets of N(0, I_p) data with n observations.
    Returns a B x (K_max - 1) array; compare the 95th percentile of its row maxima with the threshold c."""
    out = []
    for b in range(B):
        s = seed + 1000 * b + n + p
        Z = np.random.default_rng(s).standard_normal((n, p))
        out.append([ssmd_path(Z, K_max, n_init=n_init, seed=s)["J"][K] for K in range(2, K_max + 1)])
    return np.array(out)
