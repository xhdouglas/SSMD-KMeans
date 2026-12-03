# Changelog

## 1.1.0 (2026-12-01)

* First release.
* `ssmd_report()` applies SSMD k-means to a data set, with or without known groups, and produces a multi-panel figure
  and tables (Path 1, Path 2, the no-cluster reference distribution of J(K), separation of known groups); the
  command-line tool `ssmdkmeans-report` does the same for a CSV file.
* Core functions: `ssmd_kmeans()`, `ssmd_path()`, `null_reference()`, `pairwise_ssmd()`, `known_group_separation()`.
* `ssmd_report()` writes files only when `outdir` is given; random numbers come from local generators.
