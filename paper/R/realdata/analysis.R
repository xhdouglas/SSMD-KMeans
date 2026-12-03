# Section 4 in R: Paths 1 and 2 of SSMD k-means and the comparison methods on the six data sets.
#
#   Rscript analysis.R                 -> results/<tag>_J.csv, results/table3.csv, table4.csv, table5.csv
#
# The search for the best partition is randomized (k-means++ starts), and R and Python draw different starts, so
# J(K) can differ from the published values (computed with the Python code) where the search is hard: see README.md
# and compare_with_python.R.
suppressPackageStartupMessages({ library(ssmdkmeansPaper); library(mclust) })
args <- commandArgs(trailingOnly = TRUE)
here <- if (length(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))) dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))) else "."
DATA <- file.path(here, "data"); RES <- file.path(here, "results"); dir.create(RES, showWarnings = FALSE)

SETS <- list(
  "Body dimensions" = list(file = "bdims.csv", tag = "Body_dimensions", groups = c("female", "male"), kmax = 8),
  "DNA methylation" = list(file = "methylation.csv", tag = "DNA_methylation", groups = c("blood", "placenta", "other"), kmax = 10),
  "Dermatology" = list(file = "dermatology.csv", tag = "Dermatology", kmax = 8,
                       groups = c("psoriasis", "seb. dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pit. rubra pilaris")),
  "HCV" = list(file = "hcv.csv", tag = "HCV", groups = c("donor", "hepatitis", "fibrosis", "cirrhosis"), kmax = 8),
  "Diabetes" = list(file = "diabetes.csv", tag = "Diabetes", groups = NULL, kmax = 8),
  "Breast cancer" = list(file = "brca.csv", tag = "BRCA", groups = NULL, kmax = 8))
N_INIT <- 30; SEEDS <- 1:3

load_set <- function(cfg) {
  d <- read.csv(file.path(DATA, cfg$file), check.names = FALSE)
  list(X = as.matrix(d[, names(d) != "label"]), lab = as.character(d$label))
}

homogeneity <- function(truth, cl) {          # Rosenberg and Hirschberg (2007)
  tab <- table(truth, cl); n <- sum(tab)
  H_C <- -sum(rowSums(tab) / n * log(rowSums(tab) / n))
  if (H_C == 0) return(1)
  pk <- colSums(tab); H_CK <- -sum(ifelse(tab > 0, tab / n * log(sweep(tab, 2, pk, "/")), 0))
  1 - H_CK / H_C
}

separation_known <- function(X, y, folds = 10, seed = 1) {
  g <- unique(y); best <- Inf; pair <- NULL
  for (i in seq_along(g)[-length(g)]) for (j in (i + 1):length(g)) {
    A <- X[y == g[i], , drop = FALSE]; B <- X[y == g[j], , drop = FALSE]
    d <- colMeans(A) - colMeans(B); b <- sqrt(sum(d * solve(cov(A) + cov(B), d)))
    if (b < best) { best <- b; pair <- c(g[i], g[j]) }
  }
  cv_pair <- function(a, b) {
    set.seed(seed); idx <- sample(which(y %in% c(a, b))); fold <- (seq_along(idx) - 1) %% folds
    score <- numeric(length(idx))
    for (f in 0:(folds - 1)) {
      tr <- idx[fold != f]; te <- idx[fold == f]
      A <- X[tr[y[tr] == a], , drop = FALSE]; B <- X[tr[y[tr] == b], , drop = FALSE]
      S <- cov(A) + cov(B); w <- solve(S, colMeans(A) - colMeans(B)); w <- w / sqrt(sum(w * (S %*% w)))
      score[fold == f] <- sweep(X[te, , drop = FALSE], 2, (colMeans(A) + colMeans(B)) / 2) %*% w
    }
    yy <- y[idx]; sa <- score[yy == a]; sb <- score[yy == b]
    (mean(sa) - mean(sb)) / sqrt(var(sa) + var(sb))
  }
  cv <- min(unlist(lapply(seq_along(g)[-length(g)], function(i) sapply((i + 1):length(g), function(j) cv_pair(g[i], g[j])))))
  list(min = best, pair = pair, AUC = pnorm(best), CV = cv)
}

fmt <- function(v) if (is.null(v) || length(v) == 0) "–" else if (is.na(v)) "n.d." else sprintf("%.2f", v)
t3 <- t4 <- t5 <- list()
which_sets <- if (length(args)) args else names(SETS)
for (nm in which_sets) {
  cfg <- SETS[[nm]]; d <- load_set(cfg); X <- d$X; lab <- d$lab; n <- nrow(X); p <- ncol(X)
  known <- !is.null(cfg$groups); t0 <- Sys.time()
  paths <- lapply(SEEDS, function(s) ssmd_path(X, cfg$kmax, n_init = N_INIT, seed = s))
  J <- sapply(paths, `[[`, "J"); colnames(J) <- paste0("seed", SEEDS)
  write.csv(data.frame(K = 2:cfg$kmax, J, check.names = FALSE), file.path(RES, paste0(cfg$tag, "_J.csv")), row.names = FALSE)
  saveRDS(paths[[1]], file.path(RES, paste0(cfg$tag, "_path.rds")))
  kh <- paths[[1]]$K_hat
  rules <- select_rules(X, cfg$kmax)
  cat(sprintf("%s: J(K) = %s; K-hat = %d; rules %s (%.0f s)\n", nm, paste(round(J[, 1], 2), collapse = " "), kh,
              paste(names(rules), sapply(rules, `[[`, "K"), collapse = " "), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  lj <- if (kh > 1) paths[[1]]$labels[[as.character(kh)]] else rep(1L, n)
  parts <- c(list("J>=3" = list(K = kh, labels = lj)), rules)
  for (m in c("K", "min_ssmd", if (known) "homogeneity")) {
    row <- c(data = nm, metric = m)
    for (r in names(parts)) {
      v <- parts[[r]]
      row[r] <- switch(m, K = as.character(v$K), min_ssmd = if (v$K == 1) "–" else fmt(min_ssmd(X, v$labels)),
                       homogeneity = fmt(homogeneity(lab, v$labels)))
    }
    t5[[length(t5) + 1]] <- row
  }
  if (known) {
    s <- separation_known(X, lab)
    t3[[length(t3) + 1]] <- c(data = nm, n = n, p = p, min_ssmd = fmt(s$min), pair = paste(s$pair, collapse = ", "),
                              AUC = sprintf("%.3f", s$AUC), CV_SSMD = fmt(s$CV))
    K0 <- length(cfg$groups); Xs <- scale(X); set.seed(1)
    p1 <- list(KM = kmeans(X, K0, nstart = 10)$cluster, "KM-std" = kmeans(Xs, K0, nstart = 10)$cluster,
               GMM = Mclust(X, G = K0, modelNames = "VVV", verbose = FALSE)$classification,
               "SSMD k-means" = paths[[1]]$labels[[as.character(K0)]])
    row <- c(data = nm, K = K0)
    for (m in names(p1)) row[m] <- sprintf("%.2f (%s)", adjustedRandIndex(lab, p1[[m]]), fmt(min_ssmd(X, p1[[m]])))
    row["Known groups"] <- fmt(min_ssmd(X, lab))
    t4[[length(t4) + 1]] <- row
  }
}
w <- function(L, f) if (length(L)) write.csv(do.call(rbind, L), file.path(RES, f), row.names = FALSE)
w(t3, "table3.csv"); w(t4, "table4.csv"); w(t5, "table5.csv")
cat("tables written to", RES, "\n")
