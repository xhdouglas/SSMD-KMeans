"""Comparison methods and rules for choosing the number of clusters.

k-means (Lloyd, k-means++ seeding), LDA-k-means (Ding and Li, 2007) and the Gaussian mixture with unrestricted
covariances; elbow (scree plot, automated with the Kneedle rule; Satopaa et al., 2011), average silhouette width,
Calinski-Harabasz index, gap statistic with the 1-SE rule (Tibshirani, Walther and Hastie, 2001) and BIC.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score


def km(X, K, n_init=10, seed=1):
    return KMeans(K, n_init=n_init, random_state=seed).fit(X)


def gmm(X, K, n_init=5, seed=1):
    return GaussianMixture(K, covariance_type="full", n_init=n_init, random_state=seed, reg_covar=1e-6).fit(X)


def kneedle(ks, y):
    """Kneedle for a decreasing convex curve: the K whose normalized value lies farthest below the chord
    joining the two ends of the curve."""
    ks = np.asarray(ks, float); y = np.asarray(y, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0]); yn = (y - y.min()) / (y.max() - y.min())
    return int(ks[int(np.argmax((1 - x) - yn))])


def gap_statistic(X, KS, B=20, seed=1, n_init=10, W=None):
    """Gap statistic: reference data uniform over the box of the principal components; K-hat is the smallest K
    with Gap(K) >= Gap(K+1) - s(K+1).  W: optional log within-cluster sums of squares of the data for KS."""
    rng = np.random.default_rng(seed)
    Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Xp = Xc @ Vt.T
    lo, hi = Xp.min(0), Xp.max(0)
    if W is None:
        W = np.array([np.log(km(X, K, n_init, seed).inertia_) for K in KS])
    Wb = np.empty((B, len(KS)))
    for b in range(B):
        R = rng.uniform(lo, hi, Xp.shape) @ Vt
        Wb[b] = [np.log(km(R, K, n_init, seed).inertia_) for K in KS]
    gap = Wb.mean(0) - W; s = Wb.std(0) * np.sqrt(1 + 1 / B)
    KS = list(KS)
    for i in range(len(KS) - 1):
        if gap[i] >= gap[i + 1] - s[i + 1]:
            return KS[i]
    return KS[-1]


def lda_kmeans(X, K, init_labels, max_iter=30, seed=1):
    """LDA-k-means (Ding and Li, 2007): alternate LDA subspace selection (K - 1 dimensions) and k-means in
    that subspace, starting from init_labels, until the labels no longer change."""
    lab = np.asarray(init_labels).copy(); p = X.shape[1]; m = X.mean(0)
    for _ in range(max_iter):
        Sw = np.zeros((p, p)); Sb = np.zeros((p, p))
        for k in range(K):
            Xk = X[lab == k]
            if len(Xk) == 0:
                continue
            d = Xk.mean(0) - m; Sw += (Xk - Xk.mean(0)).T @ (Xk - Xk.mean(0)); Sb += len(Xk) * np.outer(d, d)
        Sw += 1e-6 * np.trace(Sw) / p * np.eye(p)
        w, V = np.linalg.eig(np.linalg.solve(Sw, Sb))
        W = np.real(V[:, np.argsort(-np.real(w))[:max(K - 1, 1)]])
        Y = X @ W
        C = np.array([Y[lab == k].mean(0) if np.any(lab == k) else Y[np.random.default_rng(seed).integers(len(Y))] for k in range(K)])
        new = KMeans(K, init=C, n_init=1, random_state=seed).fit(Y).labels_
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def select_all(X, kmax=8, gap_B=20):
    """Real-data comparison rules (Section 4): elbow, silhouette, Calinski-Harabasz and gap on k-means of the
    standardized variables, BIC on the Gaussian mixture of the raw variables, over K = 1..kmax.
    Returns {rule: (K-hat, labels)}."""
    KS = range(1, kmax + 1)
    Xs = (X - X.mean(0)) / X.std(0)
    fits = {K: km(Xs, K) for K in KS}
    out = {}
    out["Elbow"] = kneedle(list(KS), [fits[K].inertia_ for K in KS])
    out["Silhouette"] = max(range(2, kmax + 1), key=lambda K: silhouette_score(Xs, fits[K].labels_))
    out["CH"] = max(range(2, kmax + 1), key=lambda K: calinski_harabasz_score(Xs, fits[K].labels_))
    out["Gap"] = gap_statistic(Xs, KS, B=gap_B)
    bic = {K: gmm(X, K) for K in KS}
    out["BIC"] = min(KS, key=lambda K: bic[K].bic(X))
    labels = {r: (fits[k].labels_ if r != "BIC" else bic[k].predict(X)) for r, k in out.items()}
    return {r: (k, labels[r]) for r, k in out.items()}
