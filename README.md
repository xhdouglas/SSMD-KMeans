# SSMD k-means

**Discovering separable subgroups and their number**

Xiaohua Douglas Zhang, Department of Biostatistics, College of Public Health, University of Kentucky
(douglas.zhang@uky.edu)

> Zhang, X. D. *SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.*

SSMD k-means clusters data so that every pair of subgroups is separated by an optimal linear score. The separation is
measured by the strictly standardized mean difference (SSMD). The method can be used in two ways:

* **Path 1:** form a preset number of subgroups and report which pairs can be discriminated.
* **Path 2:** find the largest number of subgroups whose every pair reaches a preset SSMD *c*, such as 3, with
  K̂ = max{K : J(K) ≥ c}. When no partition qualifies, it concludes that there are no subgroups.

J(K) is the minimum over pairs of clusters of the maximized SSMD. It is compared with a no-cluster reference
distribution, simulated with the same algorithm for the data set's own *n* and *p*.

## Packages for your own data

Both packages have the same function, `ssmd_report()`. It applies SSMD k-means to a data set and produces:

* a multi-panel figure, in the style of Figures 4 and 5 of the paper for data with known groups, or Figures 7 and 8
  for data without them;
* tables of the results.

Only SSMD k-means is run.

| | Install | Source |
|---|---|---|
| **R** | `install.packages("ssmdkmeans")` (CRAN; submitted December 2026) | [`R/ssmdkmeans`](R/ssmdkmeans) |
| **Python** | `pip install ssmdkmeans` ([PyPI](https://pypi.org/project/ssmdkmeans/)) | [`python/ssmdkmeans`](python/ssmdkmeans) |

To install the development version from this repository:

```r
remotes::install_github("xhdouglas/SSMD-KMeans", subdir = "R/ssmdkmeans")
```
```bash
pip install "git+https://github.com/xhdouglas/SSMD-KMeans#subdirectory=python/ssmdkmeans"
```

Quick start in R (the Python call is the same):

```r
library(ssmdkmeans)
d <- load_example("dermatology")
rep <- ssmd_report(d$X, d$groups, name = "Dermatology", outdir = "report")   # with known groups
rep <- ssmd_report(my_data, name = "My data", outdir = "report")              # without known groups
```

See the README in each package folder for all options, the figure panels and the tables.

## Reproducing the paper

| Folder | Contents |
|---|---|
| [`paper/python`](paper/python) | The code that produced all results in the paper: the simulation study (Section 3), the six biomedical applications (Section 4), the processed data, the raw results, and the scripts for every table and figure of the paper and its supplement. It also contains the comparison methods: k-means, Gaussian mixture, elbow, silhouette, Calinski–Harabasz, gap and BIC. |
| [`paper/R`](paper/R) | An R version of the Section 4 analyses, with its own package `ssmdkmeansPaper` (version 1.0.0, including the comparison methods). It can be installed alongside `ssmdkmeans`. |

Each folder's README gives the steps.

## Versions

| Version | Where | Contents |
|---|---|---|
| `ssmdkmeans` 1.1.0 | CRAN, PyPI, `R/`, `python/` | The method and the report |
| `ssmdkmeans` 1.0.0 (Python) / `ssmdkmeansPaper` 1.0.0 (R) | `paper/` | The method and the comparison methods, as used for the paper |

## License

The code is under the MIT license (see `LICENSE`). The data sets are distributed under the licenses of their
sources: UCI data under CC BY 4.0, and TCGA as open access.
