# No-cluster reference distribution of J(K) for each data set (N(0, I_p) data with the data set's own n and p;
# the procedure is affine invariant).  100 simulated data sets for the DNA methylation data and 60 for the others.
#
#   Rscript null_reference.R [B]            -> results/null_<tag>.csv
suppressPackageStartupMessages(library(ssmdkmeansPaper))
here <- if (length(grep("--file=", commandArgs()))) dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))) else "."
args <- commandArgs(trailingOnly = TRUE); Bopt <- if (length(args)) as.integer(args[1]) else NA
sets <- list(c("bdims.csv", "Body_dimensions", 8, 60), c("methylation.csv", "DNA_methylation", 10, 100),
             c("dermatology.csv", "Dermatology", 8, 60), c("hcv.csv", "HCV", 8, 60),
             c("diabetes.csv", "Diabetes", 8, 60), c("brca.csv", "BRCA", 8, 60))
for (s in sets) {
  d <- read.csv(file.path(here, "data", s[1])); n <- nrow(d); p <- ncol(d) - 1
  B <- if (is.na(Bopt)) as.integer(s[4]) else Bopt
  J <- null_reference(n, p, K_max = as.integer(s[3]), B = B)
  write.csv(J, file.path(here, "results", paste0("null_", s[2], ".csv")), row.names = FALSE)
  cat(s[2], ": 95th percentile of max_K J(K) =", round(quantile(apply(J, 1, max, na.rm = TRUE), 0.95), 2), "\n")
}
