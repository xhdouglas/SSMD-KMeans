# SSMD k-means (Section 2.2 of the manuscript)
#
# Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
#
# Steps: affine-invariant k-means++ starts (whitened data and ICS coordinates on K - 1, K + 1 and K + 3 components),
# SSMD assignment with the pooled within-cluster covariance (equivalent to Mahalanobis assignment), objective
# J = minimum pairwise maximized SSMD with each cluster covariance shrunk toward the pooled covariance,
# lambda_k = min(0.5, p / n_k), tracking of the best partition visited, greedy single-observation refinement and
# multiple restarts.  The iterations, J and the refinement are written in C++ (src/ssmd.cpp).

#' Centre and whiten the data by the total covariance matrix
#' @export
whiten <- function(X) {
  X <- as.matrix(X)
  Xc <- sweep(X, 2, colMeans(X))
  e <- eigen(stats::cov(Xc), symmetric = TRUE)
  Xc %*% e$vectors %*% diag(1 / sqrt(e$values), ncol(X)) %*% t(e$vectors)
}

#' Invariant coordinate selection on whitened data: eigenvectors of the fourth-moment scatter matrix,
#' ordered by how far their eigenvalue (generalized kurtosis) lies from 1
#' @export
ics_coords <- function(Z) {
  n <- nrow(Z); p <- ncol(Z)
  r2 <- rowSums(Z^2)
  C4 <- crossprod(Z * r2, Z) / (n * (p + 2))
  e <- eigen(C4, symmetric = TRUE)
  Z %*% e$vectors[, order(-abs(e$values - 1)), drop = FALSE]
}

#' The four coordinate systems used for the starts
#' @export
start_frames <- function(Xw, K) {
  p <- ncol(Xw); I <- ics_coords(Xw)
  c(list(Xw), lapply(c(K - 1, K + 1, K + 3), function(m) I[, seq_len(min(m, p)), drop = FALSE]))
}

# k-means (Lloyd) from greedy k-means++ seeding (Arthur and Vassilvitskii, 2007; 2 + floor(log K) candidates per
# centre, as in scikit-learn); returns labels 0..K-1
kmeanspp <- function(F, K) {
  F <- as.matrix(F); n <- nrow(F); trials <- 2 + floor(log(K))
  d2c <- function(i) rowSums(sweep(F, 2, F[i, ])^2)
  idx <- sample.int(n, 1); d2 <- d2c(idx)
  for (k in seq_len(K - 1)) {
    cand <- if (sum(d2) > 0) sample.int(n, trials, replace = TRUE, prob = d2) else sample.int(n, trials, replace = TRUE)
    nd <- lapply(cand, function(i) pmin(d2, d2c(i)))
    b <- which.min(sapply(nd, sum)); idx <- c(idx, cand[b]); d2 <- nd[[b]]
  }
  fit <- tryCatch(suppressWarnings(stats::kmeans(F, centers = F[idx, , drop = FALSE], iter.max = 300, algorithm = "Lloyd")),
                  error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  as.integer(fit$cluster - 1L)
}

# Save the user's random number state and restore it when the calling function exits, so that the seeds used
# internally (for reproducible results) do not change the user's random number stream.
local_rng <- function(envir = parent.frame()) {
  genv <- globalenv()
  old <- if (exists(".Random.seed", envir = genv, inherits = FALSE)) get(".Random.seed", envir = genv) else NULL
  do.call(on.exit, list(substitute({
    if (is.null(OLD)) {
      if (exists(".Random.seed", envir = G, inherits = FALSE)) rm(".Random.seed", envir = G)
    } else assign(".Random.seed", OLD, envir = G)
  }, list(OLD = old, G = genv)), add = TRUE), envir = envir)
  invisible(NULL)
}

#' SSMD k-means for a given K
#'
#' @param X data matrix (n x p); it is whitened internally (the method is affine invariant)
#' @param K number of clusters
#' @param n_init k-means++ starts in each of the four coordinate systems (4 x n_init starts; 30 in Section 4)
#' @param seed random seed
#' @param refine greedy single-observation refinement (Step 6)
#' @return list(labels = 1..K, J = minimum pairwise maximized SSMD)
#' @export
ssmd_kmeans <- function(X, K, n_init = 30, seed = 1, refine = TRUE, whitened = FALSE) {
  Xw <- if (whitened) as.matrix(X) else whiten(X)
  local_rng(); set.seed(seed)
  best <- list(labels = NULL, J = -Inf)
  for (F in start_frames(Xw, K)) for (s in seq_len(n_init)) {
    lab <- kmeanspp(F, K)
    if (is.null(lab) || length(unique(lab)) < K) next
    r <- iterate_cpp(Xw, lab, K)
    if (r$J > best$J) best <- r
  }
  if (refine && is.finite(best$J)) best <- refine_cpp(Xw, best$labels, K, best$J)
  list(labels = if (is.null(best$labels)) NULL else best$labels + 1L, J = best$J)
}

#' Minimum pairwise maximized SSMD of any partition (same computation as J); NA if a cluster has fewer than p + 1
#' observations
#' @export
min_ssmd <- function(X, labels) {
  lab <- as.integer(factor(labels)) - 1L; K <- max(lab) + 1L
  if (K < 2) return(NA_real_)
  v <- J_cpp(as.matrix(X), lab, K)
  if (is.finite(v)) v else NA_real_
}

#' K x K matrix of pairwise maximized SSMD (covariances shrunk toward S_W, as for J)
#' @export
pairwise_ssmd <- function(X, labels) {
  X <- as.matrix(X); lab <- as.integer(factor(labels)); K <- max(lab); p <- ncol(X); n <- nrow(X)
  sizes <- tabulate(lab, K)
  means <- t(sapply(seq_len(K), function(k) colMeans(X[lab == k, , drop = FALSE])))
  covs <- lapply(seq_len(K), function(k) stats::cov(X[lab == k, , drop = FALSE]))
  SW <- Reduce(`+`, Map(function(S, m) (m - 1) * S, covs, sizes)) / (n - K)
  R <- Map(function(S, m) { l <- min(0.5, p / m); (1 - l) * S + l * SW }, covs, sizes)
  M <- matrix(0, K, K)
  for (i in seq_len(K - 1)) for (j in (i + 1):K) {
    d <- means[i, ] - means[j, ]; M[i, j] <- M[j, i] <- sqrt(sum(d * solve(R[[i]] + R[[j]], d)))
  }
  M
}

#' SSMD k-means for K = 2..K_max and the threshold rule K-hat = max{K : J(K) >= c} (Path 2)
#'
#' @return list(J = named vector of J(K), K_hat, labels = list of partitions, seeds)
#' @export
ssmd_path <- function(X, K_max = 8, c = 3, n_init = 30, seed = 1, refine = TRUE, verbose = FALSE) {
  Xw <- whiten(X); Ks <- 2:K_max
  fits <- lapply(Ks, function(K) {
    if (nrow(X) < K * (ncol(X) + 1)) return(list(labels = NULL, J = -Inf))
    f <- ssmd_kmeans(Xw, K, n_init = n_init, seed = seed, refine = refine, whitened = TRUE)
    if (verbose) message(sprintf("  K = %d: J(K) = %.3f", K, f$J))
    f
  })
  J <- stats::setNames(sapply(fits, `[[`, "J"), Ks)
  ok <- Ks[is.finite(J) & J >= c]
  list(J = J, K_hat = if (length(ok)) max(ok) else 1L, labels = stats::setNames(lapply(fits, `[[`, "labels"), Ks))
}

#' No-cluster reference distribution of J(K): SSMD k-means on N(0, I_p) data with the same n and p
#' @return matrix B x (K_max - 1) of J(K)
#' @export
null_reference <- function(n, p, K_max = 8, B = 60, n_init = 30, seed = 30000000, cores = 1) {
  local_rng()
  one <- function(b) {
    set.seed(seed + 1000 * b + n + p)
    Z <- matrix(stats::rnorm(n * p), n, p)
    ssmd_path(Z, K_max, n_init = n_init, seed = seed + 1000 * b + n + p)$J
  }
  bs <- seq_len(B) - 1
  rows <- if (cores > 1 && .Platform$OS.type != "windows") parallel::mclapply(bs, one, mc.cores = cores) else lapply(bs, one)
  M <- do.call(rbind, rows)
  colnames(M) <- 2:K_max
  M
}
