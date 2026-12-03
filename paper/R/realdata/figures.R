# Panel B of Figures 3-8 in R: J(K) of SSMD k-means against its no-cluster reference (mean +/- 2 SD), the threshold
# c = 3 and the selected K-hat.  Uses results/<tag>_J.csv (analysis.R) and results/null_<tag>.csv
# (null_reference.R; if absent, the Python reference in python_results/ is used when available).
#
#   Rscript figures.R              -> figures/JK_<tag>.png
here <- if (length(grep("--file=", commandArgs()))) dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))) else "."
dir.create(file.path(here, "figures"), showWarnings = FALSE)
names <- c(Body_dimensions = "Body dimensions", DNA_methylation = "DNA methylation", Dermatology = "Dermatology",
           HCV = "HCV", Diabetes = "Diabetes", BRCA = "Breast cancer")
for (tag in names(names)) {
  f <- file.path(here, "results", paste0(tag, "_J.csv")); if (!file.exists(f)) next
  r <- read.csv(f); K <- r$K; J <- r$seed1
  nf <- c(file.path(here, "results", paste0("null_", tag, ".csv")), file.path(here, "python_results", paste0("null_", tag, ".csv")))
  nf <- nf[file.exists(nf)]
  png(file.path(here, "figures", paste0("JK_", tag, ".png")), width = 1500, height = 1200, res = 250)
  par(mar = c(4.2, 4.2, 2.5, 1)); ylim <- range(c(1.5, J[is.finite(J)], 3.3))
  plot(K, J, type = "n", ylim = ylim, xlab = "Number of clusters K", ylab = "J(K)", main = names[[tag]], las = 1)
  if (length(nf)) {
    N <- read.csv(nf[1]); N <- as.matrix(N[, paste0("J_", K)]); N[!is.finite(N)] <- NA
    m <- colMeans(N, na.rm = TRUE); s <- apply(N, 2, sd, na.rm = TRUE)
    polygon(c(K, rev(K)), c(m - 2 * s, rev(m + 2 * s)), col = "grey88", border = NA); lines(K, m, lty = 2, col = "grey30")
  }
  abline(h = 3, col = "#eb6834", lty = 2, lwd = 1.5)
  lines(K, J, type = "b", pch = 19, col = "#2a78d6", lwd = 2)
  ok <- K[is.finite(J) & J >= 3]
  if (length(ok)) points(max(ok), J[K == max(ok)], cex = 2.6, col = "#eb6834", lwd = 2)
  legend("topright", c("SSMD k-means", "no-cluster reference", "c = 3"), col = c("#2a78d6", "grey30", "#eb6834"),
         lty = c(1, 2, 2), pch = c(19, NA, NA), bty = "n", cex = 0.8)
  dev.off()
}
cat("figures written to", file.path(here, "figures"), "\n")
