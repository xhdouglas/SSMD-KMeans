"""Data generation for the simulation study (Section 3 of the manuscript; Supplementary Section S1).

Core design: true K in {2, 3, 5}; p in {2, 5, 10}; three separation levels; three covariance structures; balanced or
unbalanced sizes; n = 100 K; 50 replicates per setting (8,100 data sets).

Separation levels
  "ssmd3"  population minimum pairwise maximized SSMD exactly 3;
  "sep"    Qiu-Joe separation index 0.21 (r = 3), "separated";
  "well"   Qiu-Joe separation index 0.34 (r = 4), "well separated".
Cluster means are drawn from N(0, I_p) and all of them are rescaled by one factor so that the minimum over pairs of
the population criterion equals its target.  For the Qiu-Joe levels, r(a) = a'd / (sigma_1(a) + sigma_2(a)) is
maximized numerically over a for every pair; SI = (r - 1.96) / (r + 1.96).

Covariance structures
  S1  spherical, Sigma_k = I;
  S2  common correlated covariance, Sigma_k = 0.2 I + 0.8 11';
  S3  unequal covariances, Sigma_k = Q_k Lambda_k Q_k' with a random rotation Q_k and eigenvalues from U(1, 5).
"""
import numpy as np
from scipy.optimize import minimize

KS = (2, 3, 5)
PS = (2, 5, 10)
SEPS = ("ssmd3", "sep", "well")
COVS = ("S1", "S2", "S3")
BALS = ("bal", "unbal")
PROPS = {2: (0.7, 0.3), 3: (0.6, 0.3, 0.1), 5: (0.4, 0.25, 0.15, 0.1, 0.1)}
QJ_R = {"sep": 3.0, "well": 4.0}


def settings():
    """The 162 settings of the core design, in a fixed order (setting index = position in this list)."""
    return [dict(K=K, p=p, sep=s, cov=c, bal=b) for K in KS for p in PS for s in SEPS for c in COVS for b in BALS]


def _rotation(p, rng):
    Q, R = np.linalg.qr(rng.standard_normal((p, p)))
    return Q * np.sign(np.diag(R))


def covariances(K, p, cov, rng):
    if cov == "S1":
        return np.array([np.eye(p)] * K)
    if cov == "S2":
        S = 0.2 * np.eye(p) + 0.8 * np.ones((p, p))
        return np.array([S] * K)
    out = []
    for _ in range(K):
        Q = _rotation(p, rng)
        out.append(Q @ np.diag(rng.uniform(1, 5, p)) @ Q.T)
    return np.array(out)


def pop_ssmd(d, S1, S2):
    """Population maximized SSMD between two clusters: sqrt(d' (S1 + S2)^-1 d)."""
    return float(np.sqrt(d @ np.linalg.solve(S1 + S2, d)))


def qj_r(d, S1, S2):
    """max_a a'd / (sqrt(a'S1 a) + sqrt(a'S2 a)), the quantity behind the Qiu-Joe separation index."""
    def neg(a):
        n1, n2 = np.sqrt(a @ S1 @ a), np.sqrt(a @ S2 @ a)
        return -(a @ d) / (n1 + n2)
    starts = [np.linalg.solve(S1 + S2, d), np.linalg.solve(S1, d), np.linalg.solve(S2, d), d]
    best = max(-minimize(neg, a0 / np.linalg.norm(a0), method="BFGS").fun for a0 in starts)
    return float(best)


def pairwise_min(means, covs, crit):
    K = len(means)
    f = pop_ssmd if crit == "ssmd" else qj_r
    return min(f(means[i] - means[j], covs[i], covs[j]) for i in range(K) for j in range(i + 1, K))


def scaled_means(K, p, sep, covs, rng):
    """Draw means from N(0, I_p) and rescale them so that the minimum pairwise criterion equals its target.
    Both criteria are proportional to the scale of the mean differences."""
    mu = rng.standard_normal((K, p))
    if sep == "ssmd3":
        s = 3.0 / pairwise_min(mu, covs, "ssmd")
    else:
        s = QJ_R[sep] / pairwise_min(mu, covs, "qj")
    return mu * s


def sizes_for(K, bal, n=None):
    n = 100 * K if n is None else n
    if bal == "bal":
        sz = np.full(K, n // K)
    else:
        sz = np.round(np.array(PROPS[K]) * n).astype(int)
    sz[0] += n - sz.sum()
    return sz


def _noise(rng, m, p, dist):
    """m x p standardized noise (mean 0, identity covariance) from the named distribution."""
    if dist == "normal":
        return rng.standard_normal((m, p))
    if dist == "t5":
        nu = 5.0
        return rng.standard_normal((m, p)) / np.sqrt(rng.chisquare(nu, (m, 1)) / nu) * np.sqrt((nu - 2) / nu)
    if dist == "skew":
        dlt = 0.9
        z = dlt * np.abs(rng.standard_normal((m, p))) + np.sqrt(1 - dlt ** 2) * rng.standard_normal((m, p))
        mean, var = dlt * np.sqrt(2 / np.pi), 1 - 2 * dlt ** 2 / np.pi
        return (z - mean) / np.sqrt(var)
    raise ValueError(dist)


def draw(means, covs, sizes, rng, dist="normal"):
    X, y = [], []
    for k, (m, S, nk) in enumerate(zip(means, covs, sizes)):
        L = np.linalg.cholesky(S)
        X.append(m + _noise(rng, nk, len(m), dist) @ L.T); y.append(np.full(nk, k))
    return np.vstack(X), np.concatenate(y)


def core_data(setting, rep, base_seed=20260101):
    """One data set of the core design.  Returns X, y, population minimum pairwise SSMD."""
    idx = settings().index(setting)
    rng = np.random.default_rng([base_seed, idx, rep])
    K, p = setting["K"], setting["p"]
    covs = covariances(K, p, setting["cov"], rng)
    mu = scaled_means(K, p, setting["sep"], covs, rng)
    X, y = draw(mu, covs, sizes_for(K, setting["bal"]), rng)
    return X, y, pairwise_min(mu, covs, "ssmd")


# ----------------------------------------------------------------------------- sensitivity scenarios
SENS = ("reference", "noise5", "noise20", "scale100", "t5", "skew", "outliers", "small")
REF = dict(K=3, p=5, sep="sep", cov="S2", bal="bal")


def sens_data(scenario, rep, base_seed=20260202):
    """Sensitivity scenarios (Supplementary Section S4): one factor of the reference setting
    (K = 3, p = 5, separated, S2, balanced, n = 300) is changed at a time.  Returns X, y, inlier mask."""
    rng = np.random.default_rng([base_seed, SENS.index(scenario), rep])
    K = 3
    p = 20 if scenario == "small" else 5
    covs = covariances(K, p, "S2", rng)
    mu = scaled_means(K, p, "sep", covs, rng)
    sizes = np.full(K, 30) if scenario == "small" else sizes_for(K, "bal")
    dist = {"t5": "t5", "skew": "skew"}.get(scenario, "normal")
    X, y = draw(mu, covs, sizes, rng, dist)
    inl = np.ones(len(y), bool)
    if scenario in ("noise5", "noise20"):
        X = np.hstack([X, rng.standard_normal((len(X), 5 if scenario == "noise5" else 20))])
    elif scenario == "scale100":
        X = X.copy(); X[:, 0] *= 100
    elif scenario == "outliers":
        m = int(round(0.05 * len(X))); idx = rng.choice(len(X), m, replace=False)
        lo, hi = X.min(0), X.max(0); c, h = (lo + hi) / 2, 1.5 * (hi - lo)     # box three times the range
        X = X.copy(); X[idx] = rng.uniform(c - h, c + h, (m, X.shape[1])); inl[idx] = False
    return X, y, inl


def null_data(kind, rep, n=300, p=5, base_seed=20260303):
    """Null scenarios: a single multivariate normal population, spherical or correlated (rho = 0.8)."""
    rng = np.random.default_rng([base_seed, ("spherical", "correlated").index(kind), rep])
    S = np.eye(p) if kind == "spherical" else 0.2 * np.eye(p) + 0.8 * np.ones((p, p))
    return rng.standard_normal((n, p)) @ np.linalg.cholesky(S).T
