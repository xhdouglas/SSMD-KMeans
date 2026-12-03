# Basic tests of ssmdkmeans (base R only).
library(ssmdkmeans)

# two well-separated groups are recovered, and J exceeds 3
set.seed(123)
X <- rbind(matrix(rnorm(300), 150), matrix(rnorm(300, mean = 4), 150))
truth <- rep(1:2, each = 150)
f <- ssmd_kmeans(X, 2, n_init = 3)
stopifnot(f$J > 3, ari(truth, f$labels) > 0.95)

# the user's random number stream is not changed by a function that uses a seed internally
set.seed(1); a <- runif(1)
set.seed(1); invisible(ssmd_kmeans(X, 2, n_init = 1)); b <- runif(1)
stopifnot(identical(a, b))

# affine invariance: the same partition after an invertible linear transformation
A <- matrix(c(2, 1, 0.5, 3), 2)
g <- ssmd_kmeans(X %*% A + 10, 2, n_init = 3)
stopifnot(abs(g$J - f$J) < 1e-8 || ari(f$labels, g$labels) == 1)

# Path 2 on one normal population finds no subgroups
Z <- matrix(rnorm(400), 200)
stopifnot(ssmd_path(Z, K_max = 3, n_init = 2)$K_hat == 1)

# pairwise SSMD and its minimum are consistent with J
M <- pairwise_ssmd(X, f$labels)
stopifnot(abs(min(M[upper.tri(M)]) - min_ssmd(X, f$labels)) < 1e-10)

# agreement measures
stopifnot(ari(truth, truth) == 1, homogeneity(truth, truth) == 1)

# report on the bundled data, writing to a temporary folder only
d <- load_example("dermatology")
out <- file.path(tempdir(), "ssmd_test")
r <- ssmd_report(d$X, d$groups, K_max = 6, n_init = 2, B = 2, pca_standardize = FALSE, outdir = out,
                 formats = "png", res = 50, verbose = FALSE)
stopifnot(inherits(r, "ssmd_report"), all(file.exists(r$files)), r$K_preset == 6,
          all(c("summary", "known_groups", "J_path", "path1", "path2", "assignments") %in% names(r$tables)))
unlink(out, recursive = TRUE)
