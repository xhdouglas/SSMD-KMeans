# Data with known groups (figure like Figures 4 and 5 of the paper): the dermatology data.
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
library(ssmdkmeans)
d <- load_example("dermatology")                 # five principal components, six known diseases
rep <- ssmd_report(d$X, d$groups, name = "Dermatology",
                   short_names = c("Pso", "SD", "LP", "PR", "CD", "PRP"),   # labels used in the figure
                   pca_standardize = FALSE,      # the variables are already principal components (panel A only)
                   B = 60, cores = parallel::detectCores(),               # no-cluster reference
                   outdir = "report_dermatology")
rep$tables$path2
rep$tables$crosstab_path2
