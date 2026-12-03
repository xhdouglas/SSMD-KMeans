# SSMD k-means report for a user's own data set: SSMD k-means for K = 2..K_max, Path 1 (a preset number of
# subgroups), Path 2 (the threshold rule K-hat = max{K : J(K) >= c}), the no-cluster reference distribution of J(K),
# a multi-panel figure (styles of Figures 4 and 5 of the paper with known groups, Figures 7 and 8 without) and tables
# (Tables 3, 4 and 5 of the paper, SSMD k-means only).
#
# Reference: Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.

# ---------------------------------------------------------------------------------------------- helpers
# Renumber clusters 1..K: by the known group to which most members belong (in the order of the known groups), then
# by size; without known groups, by size.
order_clusters <- function(l, y = NULL, groups = NULL) {
  K <- max(l); sizes <- tabulate(l, K)
  if (is.null(groups)) {
    o <- order(-sizes, seq_len(K))
  } else {
    maj <- sapply(seq_len(K), function(k) { t <- table(factor(y[l == k], levels = groups)); which.max(t) })
    o <- order(maj, -sizes, seq_len(K))
  }
  match(l, o)
}

# cluster sizes, means and covariances shrunk toward the pooled within-cluster covariance (as for J)
cluster_reg <- function(X, lab, K) {
  X <- as.matrix(X); p <- ncol(X); n <- nrow(X); sizes <- tabulate(lab, K)
  means <- t(sapply(seq_len(K), function(k) colMeans(X[lab == k, , drop = FALSE])))
  if (p == 1) means <- matrix(means, ncol = 1)
  covs <- lapply(seq_len(K), function(k) stats::cov(X[lab == k, , drop = FALSE]))
  SW <- Reduce(`+`, Map(function(S, m) (m - 1) * S, covs, sizes)) / (n - K)
  R <- Map(function(S, m) { l <- min(0.5, p / m); (1 - l) * S + l * SW }, covs, sizes)
  list(sizes = sizes, means = means, R = R)
}

#' Adjusted Rand index between two partitions
#' @export
ari <- function(a, b) {
  t <- table(a, b); n <- sum(t); s <- function(x) sum(choose(x, 2))
  e <- s(rowSums(t)) * s(colSums(t)) / choose(n, 2); m <- (s(rowSums(t)) + s(colSums(t))) / 2
  if (m == e) return(1)
  (s(t) - e) / (m - e)
}

#' Homogeneity of a partition with respect to known groups (Rosenberg and Hirschberg, 2007)
#' @export
homogeneity <- function(groups, clusters) {
  t <- table(groups, clusters); n <- sum(t)
  pc <- rowSums(t) / n; HC <- -sum(pc[pc > 0] * log(pc[pc > 0]))
  if (HC == 0) return(1)
  HCK <- 0
  for (k in seq_len(ncol(t))) {
    nk <- sum(t[, k]); if (nk == 0) next
    q <- t[, k] / nk; q <- q[q > 0]; HCK <- HCK - nk / n * sum(q * log(q))
  }
  1 - HCK / HC
}

#' Separation of the known groups (Table 3 of the paper)
#'
#' Maximized SSMD between every pair of known groups (group means and unshrunk covariance matrices), its minimum
#' over pairs, AUC = Phi(min SSMD), and the cross-validated minimum SSMD (direction estimated on the training folds,
#' SSMD of the scores of the held-out observations).
#' @param X data matrix; @param y known group of each observation; @param groups order of the groups
#' @return list(matrix, min, pair, AUC, CV)
#' @export
known_group_separation <- function(X, y, groups = NULL, folds = 10, seed = 1) {
  local_rng()
  X <- as.matrix(X); y <- as.character(y)
  if (is.null(groups)) groups <- sort(unique(y))
  k <- length(groups); M <- matrix(NA_real_, k, k, dimnames = list(groups, groups))
  for (i in seq_len(k - 1)) for (j in (i + 1):k) {
    A <- X[y == groups[i], , drop = FALSE]; B <- X[y == groups[j], , drop = FALSE]
    d <- colMeans(A) - colMeans(B); S <- stats::cov(A) + stats::cov(B)
    v <- tryCatch(sqrt(sum(d * solve(S, d))), error = function(e) NA_real_)
    M[i, j] <- M[j, i] <- v
  }
  ut <- which(upper.tri(M), arr.ind = TRUE); vals <- M[ut]
  if (all(is.na(vals))) {
    mn <- NA_real_; pair <- NULL
  } else {
    q <- which.min(vals); mn <- vals[q]; pair <- groups[ut[q, ]]
  }
  cv_pair <- function(g, h) {
    set.seed(seed); idx <- which(y == g | y == h); idx <- idx[sample.int(length(idx))]
    fold <- (seq_along(idx) - 1) %% folds; score <- numeric(length(idx))
    for (f in 0:(folds - 1)) {
      tr <- idx[fold != f]; te <- idx[fold == f]
      A <- X[tr[y[tr] == g], , drop = FALSE]; B <- X[tr[y[tr] == h], , drop = FALSE]
      S <- stats::cov(A) + stats::cov(B); a <- solve(S, colMeans(A) - colMeans(B)); a <- a / sqrt(sum(a * (S %*% a)))
      score[fold == f] <- sweep(X[te, , drop = FALSE], 2, (colMeans(A) + colMeans(B)) / 2) %*% a
    }
    yy <- y[idx]; sa <- score[yy == g]; sb <- score[yy == h]
    (mean(sa) - mean(sb)) / sqrt(stats::var(sa) + stats::var(sb))
  }
  cv <- tryCatch(min(apply(ut, 1, function(r) cv_pair(groups[min(r)], groups[max(r)]))), error = function(e) NA_real_)
  list(matrix = M, min = mn, pair = pair, AUC = if (is.na(mn)) NA_real_ else stats::pnorm(mn), CV = cv)
}

# ---------------------------------------------------------------------------------------------- main function
#' SSMD k-means report: figure and tables for a data set
#'
#' @param X data frame or matrix of the numeric variables used to form the subgroups (rows: observations)
#' @param groups known group of each observation, or the name of a column of \code{X}; \code{NULL} if none
#' @param name name of the data set (titles and file names)
#' @param K_max largest number of clusters examined (K = 2..K_max)
#' @param c preset SSMD threshold of Path 2 (default 3)
#' @param K_preset K preset for Path 1 (default: number of known groups; none without known groups)
#' @param n_init k-means++ starts in each of the four coordinate systems (4 x n_init starts)
#' @param seed random seed
#' @param B simulated no-cluster data sets for the reference distribution of J(K) (0 to skip)
#' @param cores cores for the reference distribution (parallel::mclapply; not on Windows)
#' @param pca if given, use the first \code{pca} principal components of X
#' @param pca_standardize standardize before principal components (for \code{pca} and for panel A)
#' @param group_order,short_names order of the known groups and short names used in the figure
#' @param external data frame of variables not used in forming the subgroups, shown by subgroup
#' @param external_scale "raw" or "z" (standardized) for the external variables
#' @param outdir output folder; \code{NULL} (default) writes no files and draws the figure on the current device
#' @param prefix file-name prefix (default: \code{name})
#' @param formats figure formats, any of "png" and "pdf"
#' @param res resolution of the PNG figure (dpi)
#' @param plot draw the figure
#' @param verbose print progress and the summary
#' @return an object of class \code{ssmd_report}
#' @export
ssmd_report <- function(X, groups = NULL, name = "Data", K_max = 8, c = 3, K_preset = NULL, n_init = 30, seed = 1,
                        refine = TRUE, B = 60, cores = 1, pca = NULL, pca_standardize = TRUE, group_order = NULL,
                        short_names = NULL, external = NULL, external_scale = c("raw", "z"), outdir = NULL,
                        prefix = NULL, formats = c("png", "pdf"), res = 300, plot = TRUE, verbose = TRUE) {
  external_scale <- match.arg(external_scale)
  # ---- data
  df <- as.data.frame(X, check.names = FALSE)
  if (is.character(groups) && length(groups) == 1 && groups %in% names(df)) {
    gcol <- groups; groups <- df[[gcol]]; df[[gcol]] <- NULL
  }
  if (is.null(colnames(X)) && !is.data.frame(X)) names(df) <- paste0("x", seq_len(ncol(df)))
  nonnum <- names(df)[!vapply(df, is.numeric, TRUE)]
  if (length(nonnum)) stop("non-numeric columns in X: ", paste(nonnum, collapse = ", "), "; pass the known groups with groups =")
  keep <- stats::complete.cases(df)
  if (!is.null(groups)) keep <- keep & !is.na(groups)
  if (!is.null(external)) {
    external <- as.data.frame(external, check.names = FALSE)
    if (nrow(external) != nrow(df)) stop("external must have one row per observation of X")
  }
  if (verbose && any(!keep)) message(sum(!keep), " observations with missing values dropped")
  rows <- if (!is.null(rownames(df))) rownames(df)[keep] else which(keep)
  df <- df[keep, , drop = FALSE]
  if (!is.null(external)) external <- external[keep, , drop = FALSE]
  original <- df; Xo <- as.matrix(df)
  y <- NULL; G <- NULL; short <- NULL
  if (!is.null(groups)) {
    gg <- groups[keep]; y <- as.character(gg)
    G <- if (!is.null(group_order)) as.character(group_order) else if (is.factor(gg)) levels(droplevels(gg)) else sort(unique(y))
    if (!setequal(G, unique(y))) stop("group_order must list every known group exactly once")
    short <- if (!is.null(short_names)) as.character(short_names) else G
    if (length(short) != length(G)) stop("short_names must have one entry per known group")
    if (length(G) < 2) { y <- NULL; G <- NULL; short <- NULL }
  }
  # ---- optional PCA, and the principal components of panel A
  sc <- function(M) if (pca_standardize) scale(M) else scale(M, scale = FALSE)
  if (!is.null(pca)) {
    sv <- svd(sc(Xo)); ve <- 100 * sv$d^2 / sum(sv$d^2)
    Xa <- sv$u[, seq_len(pca), drop = FALSE] %*% diag(sv$d[seq_len(pca)], pca)
    colnames(Xa) <- paste0("PC", seq_len(pca)); variables <- colnames(Xa)
    Tpc <- Xa[, 1:min(2, pca), drop = FALSE]
  } else {
    Xa <- Xo; variables <- colnames(Xo)
    sv <- svd(sc(Xa)); ve <- 100 * sv$d^2 / sum(sv$d^2)
    Tpc <- sv$u[, 1:min(2, ncol(Xa)), drop = FALSE] %*% diag(sv$d[1:min(2, ncol(Xa))], min(2, ncol(Xa)))
  }
  if (ncol(Tpc) < 2) Tpc <- cbind(Tpc, 0)
  pcl <- c(sprintf("PC1 (%.0f%%)", ve[1]), if (length(ve) > 1) sprintf("PC2 (%.0f%%)", ve[2]) else "PC2")
  n <- nrow(Xa); p <- ncol(Xa)
  if (is.null(K_preset) && !is.null(G)) K_preset <- length(G)
  if (!is.null(K_preset) && K_preset > K_max) K_max <- K_preset
  if (n < 2 * (p + 1)) stop(sprintf("n = %d is too small for p = %d: every cluster needs at least p + 1 observations; use fewer variables or pca =", n, p))
  # ---- SSMD k-means, K = 2..K_max
  if (verbose) message(sprintf("%s: SSMD k-means for K = 2..%d (n = %d, p = %d, %d starts)", name, K_max, n, p, 4 * n_init))
  P <- ssmd_path(Xa, K_max = K_max, c = c, n_init = n_init, seed = seed, refine = refine, verbose = verbose)
  J <- P$J
  labels <- list()
  for (K in names(P$labels)) if (!is.null(P$labels[[K]])) labels[[K]] <- order_clusters(P$labels[[K]], y, G)
  K_hat <- P$K_hat
  if (verbose && K_hat == K_max) message(sprintf("  note: K-hat = K_max = %d; consider a larger K_max (Section 2.4 of the paper)", K_max))
  null <- NULL
  if (B > 0) {
    if (verbose) message(sprintf("  no-cluster reference: %d simulated data sets (n = %d, p = %d)", B, n, p))
    null <- null_reference(n, p, K_max = K_max, B = B, n_init = n_init, cores = cores)
  }
  R <- structure(list(name = name, X = Xa, variables = variables, groups = G, y = y, short = short, c = c,
                      K_max = K_max, K_preset = K_preset, J = J, K_hat = K_hat, labels = labels, null = null,
                      pc_scores = Tpc, pc_labels = pcl, original = original, external = external, rows = rows,
                      files = character(0)), class = "ssmd_report")
  R$tables <- make_tables(R)
  # ---- write
  if (is.null(prefix)) prefix <- gsub("[^A-Za-z0-9_-]", "_", name)
  if (!is.null(outdir)) {
    dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
    for (k in names(R$tables)) {
      f <- file.path(outdir, paste0(prefix, "_", k, ".csv"))
      t <- R$tables[[k]]
      if (k %in% indexed_tables) t <- cbind(stats::setNames(data.frame(rownames(t), check.names = FALSE), ""), t)
      utils::write.csv(t, f, row.names = FALSE, na = ""); R$files <- c(R$files, f)
    }
    if (requireNamespace("openxlsx", quietly = TRUE)) {
      f <- file.path(outdir, paste0(prefix, "_tables.xlsx"))
      openxlsx::write.xlsx(R$tables, f, rowNames = names(R$tables) %in% indexed_tables); R$files <- c(R$files, f)
    }
    f <- file.path(outdir, paste0(prefix, "_summary.txt")); writeLines(summary_text(R), f); R$files <- c(R$files, f)
  }
  R$external_scale <- external_scale
  if (plot) {
    if (!is.null(outdir)) {
      for (fmt in formats) {
        f <- file.path(outdir, paste0(prefix, "_figure.", fmt))
        save_report_figure(R, f, res = res, external_scale = external_scale); R$files <- c(R$files, f)
      }
    } else {
      plot_report(R, external_scale)
    }
  }
  if (verbose) {
    message(paste(summary_text(R), collapse = "\n"))
    if (!is.null(outdir)) message(sprintf("  %d files written to %s", length(R$files), normalizePath(outdir)))
  }
  invisible(R)
}

indexed_tables <- c("known_ssmd_matrix", "pairwise_ssmd_path1", "pairwise_ssmd_path2", "crosstab_path1",
                    "crosstab_path2", "cluster_profile")

labels_path2 <- function(R) if (R$K_hat > 1) R$labels[[as.character(R$K_hat)]] else rep(1L, nrow(R$X))
labels_path1 <- function(R) if (!is.null(R$K_preset)) R$labels[[as.character(R$K_preset)]] else NULL
Jof <- function(R, K) unname(R$J[as.character(K)])
r3 <- function(v) if (is.null(v) || length(v) == 0 || !is.finite(v)) NA_real_ else round(v, 3)

summary_text <- function(R) {
  n <- nrow(R$X); p <- ncol(R$X); Jf <- R$J[is.finite(R$J)]
  t <- c(sprintf("SSMD k-means report: %s (n = %d, p = %d)", R$name, n, p),
         paste0("J(K): ", paste(sprintf("K=%s: %.2f", names(Jf), Jf), collapse = ", ")))
  if (!is.null(R$null)) {
    N <- R$null; N[!is.finite(N)] <- NA
    t <- c(t, sprintf("No-cluster reference (%d data sets): 95th percentile of max_K J(K) = %.2f (threshold c = %g)",
                      nrow(N), stats::quantile(apply(N, 1, max, na.rm = TRUE), 0.95, type = 7), R$c))
  }
  if (R$K_hat > 1) {
    t <- c(t, sprintf("Path 2 (c = %g): K-hat = %d subgroups, every pair separated by SSMD >= %.2f; sizes %s", R$c, R$K_hat,
                      Jof(R, R$K_hat), paste(tabulate(labels_path2(R)), collapse = ", ")))
  } else {
    t <- c(t, sprintf("Path 2 (c = %g): K-hat = 1, no subgroups separated at SSMD >= %g", R$c, R$c))
  }
  if (!is.null(R$K_preset)) t <- c(t, sprintf("Path 1 (preset K = %d): J(K) = %.2f", R$K_preset, Jof(R, R$K_preset)))
  if (!is.null(R$groups)) {
    s <- R$tables$known_groups
    t <- c(t, sprintf("Known groups: %d; minimum maximized SSMD = %.2f (%s), AUC = %.3f", length(R$groups), s$min_SSMD,
                      s$closest_pair, s$AUC))
    for (k in c("path1", "path2")) if (!is.null(R$tables[[k]]$ARI))
      t <- c(t, sprintf("%s vs known groups: ARI = %.2f, homogeneity = %.2f", c(path1 = "Path 1", path2 = "Path 2")[[k]],
                        R$tables[[k]]$ARI, R$tables[[k]]$homogeneity))
  }
  t
}

#' @export
print.ssmd_report <- function(x, ...) {
  cat(summary_text(x), sep = "\n"); invisible(x)
}

# ---------------------------------------------------------------------------------------------- tables
#' Tables of an SSMD k-means report (list of data frames)
#' @export
make_tables <- function(R) {
  T <- list(); X <- R$X; y <- R$y; G <- R$groups; n <- nrow(X); p <- ncol(X); Ks <- as.integer(names(R$J))
  nullp <- NA_real_
  if (!is.null(R$null)) { Nl <- R$null; Nl[!is.finite(Nl)] <- NA; nullp <- stats::quantile(apply(Nl, 1, max, na.rm = TRUE), 0.95) }
  T$summary <- data.frame(data = R$name, n = n, p = p, known_groups = if (is.null(G)) "none" else as.character(length(G)),
                          K_max = R$K_max, c = R$c, path1_K = if (is.null(R$K_preset)) "not preset" else as.character(R$K_preset),
                          path1_J = if (is.null(R$K_preset)) NA else r3(Jof(R, R$K_preset)), path2_K_hat = R$K_hat,
                          path2_min_SSMD = if (R$K_hat > 1) r3(Jof(R, R$K_hat)) else NA,
                          null_B = if (is.null(R$null)) 0L else nrow(R$null), null_p95_max_J = r3(unname(nullp)), check.names = FALSE)
  if (!is.null(G)) {
    sep <- known_group_separation(X, y, G)
    T$known_groups <- data.frame(data = R$name, n = n, p = p, known_groups = paste(G, collapse = ", "), min_SSMD = r3(sep$min),
                                 closest_pair = if (is.null(sep$pair)) "" else paste(sep$pair, collapse = " vs "),
                                 AUC = r3(sep$AUC), CV_SSMD = r3(sep$CV), check.names = FALSE)
    m <- round(sep$matrix, 3); dimnames(m) <- list(R$short, R$short); T$known_ssmd_matrix <- as.data.frame(m, check.names = FALSE)
  }
  rows <- lapply(seq_along(Ks), function(j) {
    K <- Ks[j]; v <- R$J[[j]]; lab <- R$labels[[as.character(K)]]
    r <- data.frame(K = K, J = r3(v), reaches_c = is.finite(v) && v >= R$c,
                    sizes = if (is.null(lab)) NA else paste(tabulate(lab, K), collapse = " "))
    if (!is.null(R$null)) {
      col <- Nl[, j]
      r <- cbind(r, data.frame(null_mean = r3(mean(col, na.rm = TRUE)), null_SD = r3(stats::sd(col, na.rm = TRUE)),
                               null_p95 = r3(unname(stats::quantile(col, 0.95, na.rm = TRUE)))))
    }
    if (!is.null(G)) r <- cbind(r, data.frame(ARI = if (is.null(lab)) NA else r3(ari(y, lab)),
                                              homogeneity = if (is.null(lab)) NA else r3(homogeneity(y, lab))))
    r$path <- paste(c(if (!is.null(R$K_preset) && K == R$K_preset) "Path 1 (preset K)", if (K == R$K_hat) "Path 2 (K-hat)"), collapse = ", ")
    r
  })
  T$J_path <- do.call(rbind, rows)
  for (key in c("path1", "path2")) {
    K <- if (key == "path1") R$K_preset else R$K_hat
    if (is.null(K)) next
    lab <- if (K > 1) R$labels[[as.character(K)]] else rep(1L, n)
    r <- data.frame(K = K, min_SSMD = if (K > 1) r3(Jof(R, K)) else NA, sizes = paste(tabulate(lab, K), collapse = " "))
    if (!is.null(G)) {
      r$ARI <- r3(ari(y, lab)); r$homogeneity <- r3(homogeneity(y, lab))
      if (key == "path1") r$known_groups_min_SSMD <- r3(min_ssmd(X, match(y, G)))
    }
    T[[key]] <- r
    if (K > 1) {
      M <- round(pairwise_ssmd(X, lab), 3); cl <- paste("cluster", seq_len(K)); dimnames(M) <- list(cl, cl)
      T[[paste0("pairwise_ssmd_", key)]] <- as.data.frame(M, check.names = FALSE)
      if (!is.null(G)) {
        ct <- table(factor(paste("cluster", lab), levels = cl), factor(y, levels = G))
        ct <- as.data.frame.matrix(ct); ct$total <- rowSums(ct)
        T[[paste0("crosstab_", key)]] <- ct
      }
    }
  }
  lab <- if (R$K_hat > 1) labels_path2(R) else labels_path1(R)
  if (!is.null(lab)) {
    O <- R$original; K <- max(lab)
    f <- function(x) sprintf("%s (%s)", formatC(mean(x), digits = 3, format = "g"), formatC(stats::sd(x), digits = 3, format = "g"))
    prof <- sapply(seq_len(K), function(k) sapply(O, function(v) f(v[lab == k])))
    prof <- cbind(matrix(prof, ncol = K), sapply(O, f))
    colnames(prof) <- c(sprintf("cluster %d (n = %d)", seq_len(K), tabulate(lab, K)), "all"); rownames(prof) <- names(O)
    T$cluster_profile <- as.data.frame(prof, check.names = FALSE)
    if (!is.null(R$external)) {
      E <- R$external
      T$external_by_cluster <- do.call(rbind, lapply(names(E), function(v) {
        e <- suppressWarnings(as.numeric(E[[v]]))
        pv <- tryCatch(stats::kruskal.test(e, factor(lab))$p.value, error = function(err) NA_real_)
        do.call(rbind, lapply(seq_len(K), function(k) {
          x <- e[lab == k]; x <- x[!is.na(x)]
          data.frame(variable = v, cluster = k, n = length(x), mean = r3(mean(x)), SD = r3(stats::sd(x)), median = r3(stats::median(x)),
                     Q1 = r3(unname(stats::quantile(x, 0.25))), Q3 = r3(unname(stats::quantile(x, 0.75))), kruskal_p = pv)
        }))
      }))
    }
  }
  a <- data.frame(row = R$rows)
  if (!is.null(G)) a$known_group <- y
  if (!is.null(R$K_preset)) a[[paste0("path1_cluster_K", R$K_preset)]] <- labels_path1(R)
  a[[paste0("path2_cluster_K", R$K_hat)]] <- labels_path2(R)
  for (K in names(R$labels)) a[[paste0("cluster_K", K)]] <- R$labels[[K]]
  T$assignments <- a
  T
}
