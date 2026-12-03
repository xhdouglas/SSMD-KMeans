"""SSMD k-means: core algorithm (Section 2.2 of the manuscript).

Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.

Steps: affine-invariant k-means++ starts (whitened data and ICS coordinates on K-1, K+1 and K+3 components),
SSMD assignment with the pooled within-cluster covariance (equivalent to Mahalanobis assignment), objective
J = minimum pairwise maximized SSMD with each cluster covariance shrunk toward the pooled covariance,
lambda_k = min(0.5, p / n_k), tracking of the best partition visited, greedy single-observation refinement,
and multiple restarts.  The refinement is compiled with numba when it is installed (identical moves to the
pure-NumPy version `_refine_numpy`, which is used otherwise).
"""
import numpy as np
from sklearn.cluster import KMeans


# ----------------------------------------------------------------------------- coordinates
def whiten(X):
    """Centre and whiten by the total covariance matrix (affine-invariant coordinates)."""
    Xc = X - X.mean(0)
    w, V = np.linalg.eigh(np.cov(Xc.T))
    return Xc @ (V @ np.diag(w ** -0.5) @ V.T)


def ics_coords(Z):
    """Invariant coordinate selection on whitened data Z: eigenvectors of the fourth-moment scatter
    C4 = 1/(n(p+2)) sum ||z||^2 z z', ordered by |generalized kurtosis - 1| (largest first)."""
    n, p = Z.shape
    C4 = (Z * (Z ** 2).sum(1)[:, None]).T @ Z / (n * (p + 2))
    w, V = np.linalg.eigh(C4)
    return Z @ V[:, np.argsort(-np.abs(w - 1))]


def start_frames(Xw, K):
    """The four coordinate systems used for k-means++ starts: whitened data and the first K-1, K+1
    and K+3 invariant coordinates."""
    p = Xw.shape[1]
    I = ics_coords(Xw)
    return [Xw] + [I[:, :min(m, p)] for m in (K - 1, K + 1, K + 3)]


# ----------------------------------------------------------------------------- SSMD
def cluster_stats(X, labels, K):
    sizes = np.bincount(labels, minlength=K)
    p = X.shape[1]
    means = np.array([X[labels == k].mean(0) if sizes[k] else np.full(p, np.nan) for k in range(K)])
    covs = np.array([np.cov(X[labels == k].T) if sizes[k] > 1 else np.full((p, p), np.nan) for k in range(K)])
    return sizes, means, covs


def reg_cov(covs, sizes, p):
    """Shrink each cluster covariance toward the pooled within-cluster covariance S_W,
    lambda_k = min(0.5, p / n_k) (Section 2.2, Step 2)."""
    sizes = np.asarray(sizes, float)
    n, K = sizes.sum(), len(sizes)
    SW = np.tensordot(sizes - 1, covs, axes=1) / (n - K)
    lam = np.minimum(0.5, p / sizes)
    return (1 - lam)[:, None, None] * covs + lam[:, None, None] * SW


def pairwise_maxssmd(means, R):
    """K x K matrix of maximized SSMD, beta_kl = sqrt(d' (R_k + R_l)^-1 d), and its upper triangle
    in np.triu_indices(K, 1) order."""
    K = len(means)
    Mat = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            d = means[i] - means[j]
            Mat[i, j] = Mat[j, i] = np.sqrt(d @ np.linalg.solve(R[i] + R[j], d))
    return Mat, Mat[np.triu_indices(K, 1)]


def J_of(X, labels, K):
    """Objective J = minimum pairwise maximized SSMD; -inf if a cluster has fewer than p + 1 members."""
    sizes, means, covs = cluster_stats(X, labels, K)
    if sizes.min() < X.shape[1] + 1:
        return -np.inf
    R = reg_cov(covs, sizes, X.shape[1]); I, Jx = np.triu_indices(K, 1); d = means[I] - means[Jx]
    return float(np.sqrt(np.einsum("mp,mp->m", d, np.linalg.solve(R[I] + R[Jx], d[:, :, None])[:, :, 0]).min()))


def min_ssmd(X, labels):
    """Minimum pairwise maximized SSMD of any partition (same computation as J); nan if undefined."""
    u, lab = np.unique(labels, return_inverse=True)
    if len(u) < 2:
        return np.nan
    v = J_of(X, lab, len(u))
    return float(v) if np.isfinite(v) else np.nan


# ----------------------------------------------------------------------------- algorithm
def _assign(X, labels, K):
    sizes, means, covs = cluster_stats(X, labels, K)
    if sizes.min() < X.shape[1] + 1:
        return None
    SW = np.tensordot(sizes - 1.0, covs, axes=1) / (len(X) - K)
    Si = np.linalg.inv(SW)
    D = np.stack([np.einsum("ij,jk,ik->i", X - means[k], Si, X - means[k]) for k in range(K)], 1)
    return D.argmin(1)


def _J_from_sums(cnt, S1, S2, p, n, K):
    """J from per-cluster counts, sums and sums of outer products (same quantities as J_of)."""
    if cnt.min() < p + 1:
        return -np.inf
    means = S1 / cnt[:, None]
    covs = (S2 - cnt[:, None, None] * means[:, :, None] * means[:, None, :]) / (cnt - 1)[:, None, None]
    SW = np.tensordot(cnt - 1.0, covs, axes=1) / (n - K)
    lam = np.minimum(0.5, p / cnt)
    R = (1 - lam)[:, None, None] * covs + lam[:, None, None] * SW
    I, Jx = np.triu_indices(K, 1)
    d = means[I] - means[Jx]
    v = np.einsum("mp,mp->m", d, np.linalg.solve(R[I] + R[Jx], d[:, :, None])[:, :, 0])
    return np.sqrt(v.min())


def _refine_numpy(X, labels, K, best):
    """Greedy single-observation refinement (Step 6): repeated full passes; for each observation, every other
    cluster is tried in turn and a move is kept whenever it increases J. Cluster sums are updated incrementally,
    so each candidate move costs O(K p^2 + K^2 p^3) instead of O(n p^2); the moves accepted are those of the
    direct implementation (_refine_direct)."""
    n, p = X.shape
    cnt = np.bincount(labels, minlength=K).astype(float)
    S1 = np.array([X[labels == k].sum(0) for k in range(K)])
    S2 = np.array([X[labels == k].T @ X[labels == k] for k in range(K)])
    outer = None
    improved = True
    while improved:
        improved = False
        for i in range(n):
            x = X[i]; xx = np.outer(x, x); old = labels[i]
            for k in range(K):
                if k == old:
                    continue
                cnt[old] -= 1; S1[old] -= x; S2[old] -= xx; cnt[k] += 1; S1[k] += x; S2[k] += xx
                v = _J_from_sums(cnt, S1, S2, p, n, K)
                if v > best + 1e-12:
                    best, improved = v, True; labels[i] = k; old = k
                else:
                    cnt[k] -= 1; S1[k] -= x; S2[k] -= xx; cnt[old] += 1; S1[old] += x; S2[old] += xx
    return labels, best


try:
    import numba as _nb

    @_nb.njit(cache=True)
    def _J_sums_nb(cnt, S1, S2, p, n, K, a, b, thr):
        """sqrt of the minimum pairwise d'(R_i + R_j)^-1 d from cluster counts and sums.  Pairs involving clusters a
        and b (the two clusters changed by a move) are evaluated first, and the evaluation stops with -inf as soon
        as a pair is not above thr, so the decision (J > thr) is the same as with the full minimum."""
        for k in range(K):
            if cnt[k] < p + 1:
                return -np.inf
        means = np.empty((K, p)); covs = np.empty((K, p, p)); SW = np.zeros((p, p))
        for k in range(K):
            for u in range(p):
                means[k, u] = S1[k, u] / cnt[k]
            for u in range(p):
                for v in range(p):
                    covs[k, u, v] = (S2[k, u, v] - cnt[k] * means[k, u] * means[k, v]) / (cnt[k] - 1)
                    SW[u, v] += (cnt[k] - 1.0) * covs[k, u, v]
        SW /= (n - K)
        R = np.empty((K, p, p))
        for k in range(K):
            lam = min(0.5, p / cnt[k])
            R[k] = (1 - lam) * covs[k] + lam * SW
        vmin = np.inf
        for stage in range(2):
            for i in range(K):
                for j in range(i + 1, K):
                    first = (i == a) or (i == b) or (j == a) or (j == b)
                    if (stage == 0) != first:
                        continue
                    d = means[i] - means[j]
                    v = d @ np.linalg.solve(R[i] + R[j], d)
                    if np.sqrt(v) <= thr:
                        return -np.inf
                    if v < vmin:
                        vmin = v
        return np.sqrt(vmin)

    @_nb.njit(cache=True)
    def _refine_nb(X, labels, K, best):
        n, p = X.shape
        cnt = np.zeros(K); S1 = np.zeros((K, p)); S2 = np.zeros((K, p, p))
        for i in range(n):
            k = labels[i]; cnt[k] += 1; S1[k] += X[i]; S2[k] += np.outer(X[i], X[i])
        improved = True
        while improved:
            improved = False
            for i in range(n):
                x = X[i]; xx = np.outer(x, x); old = labels[i]
                for k in range(K):
                    if k == old:
                        continue
                    cnt[old] -= 1; S1[old] -= x; S2[old] -= xx; cnt[k] += 1; S1[k] += x; S2[k] += xx
                    v = _J_sums_nb(cnt, S1, S2, p, n, K, old, k, best + 1e-12)
                    if v > best + 1e-12:
                        best = v; improved = True; labels[i] = k; old = k
                    else:
                        cnt[k] -= 1; S1[k] -= x; S2[k] -= xx; cnt[old] += 1; S1[old] += x; S2[old] += xx
        return labels, best

    def _refine(X, labels, K, best):
        lab, b = _refine_nb(np.ascontiguousarray(X, dtype=np.float64), labels.astype(np.int64), K, float(best))
        return lab, float(b)
except ImportError:                                   # pragma: no cover
    _refine = _refine_numpy


def _refine_direct(X, labels, K, best):
    improved = True
    while improved:
        improved = False
        for i in range(len(labels)):
            old = labels[i]
            for k in range(K):
                if k == old:
                    continue
                labels[i] = k
                v = J_of(X, labels, K)
                if v > best + 1e-12:
                    best, old, improved = v, k, True
            labels[i] = old
    return labels, best


def maxssmd_kmeans(Xw, K, seed=1, n_init=30, Xs=None, max_iter=100, refine=True):
    """SSMD k-means (Steps 2-7). Returns (labels, J). n_init k-means++ starts in each frame of Xs."""
    frames = Xs if Xs is not None else start_frames(Xw, K)
    rng = np.random.RandomState(seed)
    best_lab, best_J = None, -np.inf
    for F in frames:
        for _ in range(n_init):
            lab = KMeans(K, n_init=1, random_state=rng.randint(1 << 30)).fit(F).labels_
            seen = set()
            for _ in range(max_iter):
                v = J_of(Xw, lab, K)
                if v > best_J:
                    best_J, best_lab = v, lab.copy()
                key = lab.tobytes()
                if key in seen:
                    break
                seen.add(key)
                new = _assign(Xw, lab, K)
                if new is None or np.array_equal(new, lab):
                    break
                lab = new
    if refine and best_lab is not None and np.isfinite(best_J):
        best_lab, best_J = _refine(Xw, best_lab.copy(), K, best_J)
    return best_lab, float(best_J)
