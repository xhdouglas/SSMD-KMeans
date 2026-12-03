# SSMD k-means (R): reproducing Section 4 of the paper

> This folder reproduces the paper. To apply SSMD k-means to your own data, use the released package
> `ssmdkmeans` (CRAN, or the folder `R/ssmdkmeans` at the top of this repository). The package here is named
> `ssmdkmeansPaper` (version 1.0.0), so both can be installed side by side; it also contains the comparison methods
> used in the paper.

R implementation of SSMD k-means and the threshold rule, with scripts that apply them to the six biomedical data sets
of Section 4 of

> Zhang, X. D. *SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.*

The results reported in the paper were computed with the Python code (folder `paper/python/` of the repository), which also
contains the simulation study. This R version implements the same algorithm (Section 2.2): affine-invariant
k-means++ starts in four coordinate systems, SSMD assignment with the pooled covariance, objective J = minimum
pairwise maximized SSMD with the covariances shrunk toward the pooled covariance, greedy refinement and restarts; the
iterations, J and the refinement are written in C++ (Rcpp).

## Installation

```r
install.packages(c("Rcpp", "cluster", "mclust", "survival", "jsonlite"))
install.packages("ssmdkmeansPaper", repos = NULL, type = "source")   # from this folder (paper/R)
```

or, from a shell in this folder, `R CMD INSTALL ssmdkmeansPaper` (a C++ compiler is needed).

## Quick start

```r
library(ssmdkmeansPaper)
res <- ssmd_path(X, K_max = 8, c = 3)     # X: n x p matrix
res$J                                     # J(K), K = 2..8
res$K_hat                                 # K-hat = max{K : J(K) >= 3}
pairwise_ssmd(X, res$labels[[as.character(res$K_hat)]])

fit <- ssmd_kmeans(X, K = 3)              # Path 1: a preset number of subgroups (fit$labels, fit$J)

ref <- null_reference(nrow(X), ncol(X), K_max = 8, B = 60)   # no-cluster reference for the same n and p
quantile(apply(ref, 1, max), 0.95)                            # must be below c
```

`Rscript examples/quickstart.R` runs a small example.

| Function | Purpose |
|---|---|
| `ssmd_kmeans(X, K, n_init = 30, seed = 1, refine = TRUE)` | SSMD k-means for one K (4 x `n_init` starts) |
| `ssmd_path(X, K_max, c = 3)` | J(K) for K = 2..K_max and the threshold rule |
| `pairwise_ssmd(X, labels)`, `min_ssmd(X, labels)` | Pairwise maximized SSMD of any partition and its minimum |
| `null_reference(n, p, K_max, B)` | No-cluster reference distribution of J(K) |
| `select_rules(X, K_max)` | Elbow (Kneedle), silhouette, Calinski–Harabasz and gap on standardized k-means; BIC (mclust, VVV) |

## Section 4 in R

```bash
cd realdata
Rscript analysis.R             # J(K) with three sets of starts, Paths 1 and 2, Tables 3-5 -> results/
Rscript null_reference.R       # no-cluster references (slow)                              -> results/null_<tag>.csv
Rscript figures.R              # J(K) against the no-cluster reference                     -> figures/JK_<tag>.png
Rscript outcomes.R             # diabetes progression and breast cancer survival (Sections 4.6, S7.2)
Rscript compare_with_python.R  # J(K) in R next to the published (Python) values
```

`realdata/data/` holds the processed data sets (the same files as in the Python version, which also documents how they
were built), and `realdata/python_results/` the published results computed with the Python code.

## Agreement with the published (Python) results

The search for the best partition starts from random k-means++ seeds, and R and Python draw different seeds, so J(K)
can differ where several partitions have similar J. With three sets of starts in each language
(`results/compare_with_python.txt`):

* the selected number of subgroups K̂ is the same in all six data sets (2, 8, 5, 3, 1 and 2) for every set of starts;
* J(K) agrees to two decimals wherever the best partition is well defined (for example J(2) = 4.01, 10.93, 7.12,
  4.85 for body dimensions, DNA methylation, dermatology and breast cancer, and J(5) = 4.16 for dermatology);
* where the paper already reports that the result depends on the starts, R and Python vary in the same way: J(8) of
  the DNA methylation data was 3.39, 3.01 and 3.62 in Python and 3.33, 4.16 and 3.13 in R; J(3) of the body
  dimensions data reached the threshold with two of the three sets of starts in Python and with none in R.
* comparison methods: the rules select the same K in R and Python, except BIC in the DNA methylation (6 in R, 10 in
  Python) and breast cancer data (3 and 4), because mclust and scikit-learn fit the Gaussian mixture differently; the
  k-means and Gaussian mixture partitions themselves can also differ slightly.

## License

MIT (see `LICENSE`).
