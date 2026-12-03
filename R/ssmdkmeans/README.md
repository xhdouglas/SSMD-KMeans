# ssmdkmeans (R)

**SSMD k-means: discovering separable subgroups and their number**

Author: Xiaohua Douglas Zhang (Department of Biostatistics, College of Public Health, University of Kentucky;
douglas.zhang@uky.edu) · Version 1.1.0 · December 1, 2026 · License: MIT

This is the R version of the Python package `ssmdkmeans`. The two have the same functions, figure and tables. The
core iterations are written in C++ through Rcpp. Only SSMD k-means is run; no other clustering method is used.

> Zhang, X. D. *SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.*

## Installation

```r
install.packages("ssmdkmeans")                                    # from CRAN, once available
# or from the source file (a C++ compiler is needed: Rtools on Windows)
install.packages("Rcpp")
install.packages("ssmdkmeans_1.1.0.tar.gz", repos = NULL, type = "source")
# or, from GitHub:  remotes::install_github("xhdouglas/<repository>", subdir = "R/ssmdkmeans")
```

The package `openxlsx`, if it is installed, is used to write all tables to one Excel workbook.

## Quick start

```r
library(ssmdkmeans)
df <- read.csv("my_data.csv")

# (1) data with known groups: figure like Figures 4 and 5 of the paper, and tables like Tables 3-5
rep <- ssmd_report(df, groups = "group", name = "My data", outdir = "my_report")

# (2) data without known groups: figure like Figures 7 and 8
rep <- ssmd_report(df, name = "My data", outdir = "my_report")
rep <- ssmd_report(df, name = "My data", K_preset = 3)             # also show Path 1 with 3 subgroups
rep <- ssmd_report(df, name = "My data", external = markers)       # plus variables not used in forming the subgroups

rep                   # summary of Path 1 and Path 2
rep$tables$path2      # every table is a data frame
plot_report(rep)      # draw the figure on the current device
```

There are two worked examples, which use data from the paper:
`system.file("examples", package = "ssmdkmeans")` holds `example_known_groups.R` (dermatology data) and
`example_no_known_groups.R` (diabetes data). `load_example()` loads these data sets.

## Output

With `outdir` given, `ssmd_report()` writes `<name>_figure.png`, `<name>_figure.pdf`, one CSV file per table and
`<name>_summary.txt` to that folder. Without it (the default), nothing is written and the figure is drawn on the
current graphics device. Functions that use a seed restore your random number state when they finish.

* **Figure with known groups** (as Figures 4 and 5):
  * A: first two principal components by known group.
  * B: J(K) with the no-cluster reference (mean ± 2 SD), the threshold *c*, Path 1 (square) and Path 2 (circle).
  * C: maximized SSMD between every pair of known groups.
  * D, E, …: consecutive pairs of the Path 2 subgroups, each on its maximized-SSMD direction. If K̂ = 1, the Path 1
    subgroups are shown instead.
* **Figure without known groups** (as Figures 7 and 8):
  * A: first two principal components by Path 2 subgroup.
  * B: J(K).
  * C, …: the Path 2 subgroups. If Path 2 finds none and `K_preset` is given, the consecutive pairs of the Path 1
    subgroups are shown instead.
  * A last panel shows the `external` variables by subgroup (as Figure 8D).
* **Tables:**
  * `summary`
  * `known_groups`: as Table 3. Minimum maximized SSMD, closest pair, AUC and cross-validated SSMD.
  * `known_ssmd_matrix`
  * `J_path`: J(K), sizes, the reference mean, SD and 95th percentile, and ARI and homogeneity with known groups.
  * `path1`: as Table 4, SSMD k-means only.
  * `path2`: as Table 5, SSMD k-means only.
  * `pairwise_ssmd_path1` and `pairwise_ssmd_path2`
  * `crosstab_path1` and `crosstab_path2`: subgroups by known groups.
  * `cluster_profile`: mean (SD) of each variable by subgroup.
  * `external_by_cluster`, with the Kruskal–Wallis *p*-value.
  * `assignments`

## Main arguments

| Argument | Default | Meaning |
|---|---|---|
| `K_max` | 8 | The largest K examined. If K̂ = K_max, increase it. |
| `c` | 3 | SSMD threshold of Path 2 |
| `K_preset` | number of known groups | K for Path 1 |
| `n_init` | 30 | Starts in each of the four affine-invariant coordinate systems (120 in all) |
| `B`, `cores` | 60, 1 | Simulated no-cluster data sets for the reference (0 skips it), and the cores used for them (not on Windows) |
| `pca`, `pca_standardize` | NULL, TRUE | Form the subgroups from the first `pca` principal components. Every subgroup needs more than *p* observations. |
| `short_names`, `group_order` | | Labels and order of the known groups in the figure |
| `external`, `external_scale` | | Variables not used in forming the subgroups, on their own scale (`"raw"`) or standardized (`"z"`) |

The random number generators of R and Python differ, so the two packages can give slightly different partitions,
and J(K) can differ at values of K where the optimum is hard to reach. In the paper's data sets, both select the same
K̂.
