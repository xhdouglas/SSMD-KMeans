# Quick start: three elongated groups; SSMD k-means with the threshold rule J(K) >= 3.
library(ssmdkmeansPaper)
set.seed(1)
S <- matrix(c(1, 0.95, 0.95, 1), 2); L <- t(chol(S))
mu <- list(c(-0.95, 0.95), c(0, 0), c(0.95, -0.95))
X <- do.call(rbind, lapply(mu, function(m) t(m + L %*% matrix(rnorm(200), 2))))

res <- ssmd_path(X, K_max = 8, c = 3)
print(round(res$J, 2))
cat("K-hat = max{K: J(K) >= 3} =", res$K_hat, "\n")
print(round(pairwise_ssmd(X, res$labels[[as.character(res$K_hat)]]), 2))
ref <- null_reference(nrow(X), ncol(X), K_max = 8, B = 10, n_init = 3)   # use B >= 60 and n_init = 30 in practice
cat("no-cluster reference: 95th percentile of max_K J(K) =", round(quantile(apply(ref, 1, max), 0.95), 2), "(must be below 3)\n")
