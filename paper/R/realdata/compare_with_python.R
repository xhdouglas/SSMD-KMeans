# J(K) of SSMD k-means computed in R (results/<tag>_J.csv, from analysis.R) next to the published values computed with
# the Python code (python/realdata/results/paths_<tag>.json, three sets of starts each).
suppressPackageStartupMessages(library(jsonlite))
here <- if (length(grep("--file=", commandArgs()))) dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))) else "."
py <- file.path(here, "python_results")
for (tag in c("Body_dimensions", "DNA_methylation", "Dermatology", "HCV", "Diabetes", "BRCA")) {
  f <- file.path(here, "results", paste0(tag, "_J.csv")); g <- file.path(py, paste0("paths_", tag, ".json"))
  if (!file.exists(f) || !file.exists(g)) next
  r <- read.csv(f); P <- fromJSON(gsub("NaN", "null", paste(readLines(g, warn = FALSE), collapse = "")))
  Ks <- r$K; pyJ <- sapply(Ks, function(K) P$byK[[as.character(K)]]$J)
  out <- data.frame(K = Ks, Python_seed1 = round(pyJ, 2), Python_seed2 = round(P$seed2[seq_along(Ks)], 2), Python_seed3 = round(P$seed3[seq_along(Ks)], 2),
                    R_seed1 = round(r$seed1, 2), R_seed2 = round(r$seed2, 2), R_seed3 = round(r$seed3, 2))
  cat("\n", tag, "\n"); print(out, row.names = FALSE)
}
