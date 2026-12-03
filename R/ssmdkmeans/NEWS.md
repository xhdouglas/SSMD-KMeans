# ssmdkmeans 1.1.0 (2026-12-01)

* First release on CRAN.
* `ssmd_report()` applies SSMD k-means to a data set, with or without known groups, and writes a multi-panel figure
  and tables (Path 1, Path 2, the no-cluster reference distribution of J(K), separation of known groups).
* Core functions: `ssmd_kmeans()`, `ssmd_path()`, `null_reference()`, `pairwise_ssmd()`, `min_ssmd()`.
* Functions that use a seed restore the user's random number state on exit.
