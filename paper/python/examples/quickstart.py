"""Quick start: three elongated groups; SSMD k-means with the threshold rule J(K) >= 3."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from ssmdkmeans import ssmd_path, pairwise_ssmd, null_reference

rng = np.random.default_rng(1)
S = np.array([[1, 0.95], [0.95, 1]]); L = np.linalg.cholesky(S)
X = np.vstack([m + rng.standard_normal((100, 2)) @ L.T for m in ([-0.95, 0.95], [0, 0], [0.95, -0.95])])

res = ssmd_path(X, K_max=8, c=3)
print("J(K):", {K: round(v, 2) for K, v in res["J"].items()})
print("K-hat = max{K: J(K) >= 3} =", res["K_hat"])
print("pairwise SSMD of the selected subgroups:\n", np.round(pairwise_ssmd(X, res["labels"][res["K_hat"]]), 2))
ref = null_reference(len(X), X.shape[1], K_max=8, B=10, n_init=3)   # use B >= 60 and n_init = 30 in practice
print("no-cluster reference: 95th percentile of max_K J(K) =", round(np.quantile(ref.max(1), 0.95), 2), "(must be below 3)")
