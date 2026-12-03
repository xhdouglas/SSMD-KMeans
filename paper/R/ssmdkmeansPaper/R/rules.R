# Comparison rules for choosing the number of clusters (Sections 3 and 4): elbow (scree plot with the Kneedle rule),
# average silhouette width, Calinski-Harabasz index and gap statistic (1-SE rule) on k-means of the standardized
# variables, and BIC of the Gaussian mixture with unrestricted covariances (mclust model "VVV").

km_fit <- function(X, K, nstart = 10) {
  if (K == 1) return(list(cluster = rep(1L, nrow(X)), tot.withinss = sum(scale(X, scale = FALSE)^2)))
  suppressWarnings(stats::kmeans(X, K, nstart = nstart, iter.max = 100))
}

#' Kneedle rule for a decreasing convex curve
#' @export
kneedle <- function(ks, y) {
  x <- (ks - ks[1]) / (ks[length(ks)] - ks[1]); yn <- (y - min(y)) / (max(y) - min(y))
  ks[which.max((1 - x) - yn)]
}

ch_index <- function(X, cl) {
  n <- nrow(X); K <- length(unique(cl)); m <- colMeans(X)
  W <- sum(sapply(unique(cl), function(k) sum(scale(X[cl == k, , drop = FALSE], scale = FALSE)^2)))
  B <- sum(sapply(unique(cl), function(k) sum(cl == k) * sum((colMeans(X[cl == k, , drop = FALSE]) - m)^2)))
  (B / (K - 1)) / (W / (n - K))
}

#' Gap statistic: reference data uniform over the box of the principal components; smallest K with
#' Gap(K) >= Gap(K + 1) - s(K + 1)
#' @export
gap_statistic <- function(X, Ks, B = 20, nstart = 10, seed = 1) {
  set.seed(seed)
  Xc <- scale(X, scale = FALSE); V <- svd(Xc)$v; Xp <- Xc %*% V
  lo <- apply(Xp, 2, min); hi <- apply(Xp, 2, max)
  W <- sapply(Ks, function(K) log(km_fit(X, K, nstart)$tot.withinss))
  Wb <- t(sapply(seq_len(B), function(b) {
    R <- sapply(seq_along(lo), function(j) stats::runif(nrow(X), lo[j], hi[j])) %*% t(V)
    sapply(Ks, function(K) log(km_fit(R, K, nstart)$tot.withinss))
  }))
  gap <- colMeans(Wb) - W; s <- apply(Wb, 2, stats::sd) * sqrt(1 + 1 / B)
  for (i in seq_len(length(Ks) - 1)) if (gap[i] >= gap[i + 1] - s[i + 1]) return(Ks[i])
  Ks[length(Ks)]
}

#' Comparison rules over K = 1..K_max; returns a list of (K, labels) for each rule
#' @export
select_rules <- function(X, K_max = 8, gap_B = 20, seed = 1) {
  set.seed(seed)
  X <- as.matrix(X); Xs <- scale(X); Ks <- 1:K_max
  fits <- lapply(Ks, function(K) km_fit(Xs, K))
  W <- sapply(fits, `[[`, "tot.withinss")
  out <- list()
  out$Elbow <- kneedle(Ks, W)
  D <- stats::dist(Xs)
  out$Silhouette <- (2:K_max)[which.max(sapply(2:K_max, function(K) mean(cluster::silhouette(fits[[K]]$cluster, D)[, 3])))]
  out$CH <- (2:K_max)[which.max(sapply(2:K_max, function(K) ch_index(Xs, fits[[K]]$cluster)))]
  out$Gap <- gap_statistic(Xs, Ks, B = gap_B, seed = seed)
  bic <- mclust::mclustBIC(X, G = Ks, modelNames = "VVV", verbose = FALSE)
  out$BIC <- Ks[which.max(bic[, "VVV"])]                       # mclust reports -BIC (larger is better)
  res <- lapply(out, function(K) list(K = K, labels = if (K == 1) rep(1L, nrow(X)) else fits[[K]]$cluster))
  res$BIC$labels <- if (out$BIC == 1) rep(1L, nrow(X)) else
    mclust::Mclust(X, G = out$BIC, modelNames = "VVV", verbose = FALSE)$classification
  res
}
