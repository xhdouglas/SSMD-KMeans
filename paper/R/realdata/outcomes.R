# Outcomes not used in forming the subgroups (Sections 4.6 and S7.2): diabetes progression by the Path 1 subgroups
# (K = 3) and overall survival of the breast cancer subgroup (Path 2).  Requires results/<tag>_path.rds from analysis.R.
#
#   Rscript outcomes.R
suppressPackageStartupMessages({ library(ssmdkmeansPaper); library(survival) })
here <- if (length(grep("--file=", commandArgs()))) dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))) else "."
D <- function(f) file.path(here, "data", f); R <- function(f) file.path(here, "results", f)

# diabetes
X <- as.matrix(read.csv(D("diabetes.csv"))[, 1:7]); y <- read.csv(D("diabetes_outcome.csv"))$target
l3 <- readRDS(R("Diabetes_path.rds"))$labels[["3"]]; l3 <- match(l3, order(-tabulate(l3)))   # numbered by size
cat("Diabetes: subgroup sizes", tabulate(l3), "; mean progression", round(tapply(y, l3, mean)), "\n")
cat("  ANOVA p =", format(anova(lm(y ~ factor(l3)))[1, 5], digits = 2), "\n")
cat(sprintf("  R^2: subgroups %.2f; seven measurements %.2f\n", summary(lm(y ~ factor(l3)))$r.squared, summary(lm(y ~ X))$r.squared))

# breast cancer
l <- readRDS(R("BRCA_path.rds"))$labels[["2"]]; sub <- as.integer(l == which.min(tabulate(l)))
o <- read.csv(D("brca_outcome.csv"), row.names = 1, check.names = FALSE)
st <- sub("^Stage ", "", o$stage); st <- ifelse(is.na(st), "X", ifelse(grepl("^IV", st), "IV", ifelse(grepl("^III", st), "III",
             ifelse(grepl("^II", st), "II", ifelse(grepl("^I", st), "I", "X")))))
d <- data.frame(time = o[["OS.time"]] / 365.25, E = o[["OS"]], sub = sub, age = o$age, stage = factor(st, c("I", "II", "III", "IV", "X")))
d <- d[!is.na(d$time) & d$time > 0, ]
cat(sprintf("\nBreast cancer: subgroup %d tumours; with follow-up %d (deaths %d in the subgroup, %d in the others)\n",
            sum(sub), nrow(d), sum(d$E[d$sub == 1]), sum(d$E[d$sub == 0])))
cat("  log-rank p =", round(1 - pchisq(survdiff(Surv(time, E) ~ sub, d)$chisq, 1), 2), "\n")
f <- coxph(Surv(time, E) ~ sub + age + stage, d)
cat("  proportional hazards (log time), p =", round(cox.zph(f, transform = log)$table["sub", "p"], 3), "\n")
hr <- function(dd, form) { s <- summary(coxph(form, dd))$conf.int["sub", ]; sprintf("%.2f (95%% CI %.2f-%.2f)", s[1], s[3], s[4]) }
for (t in c(2, 3, 5)) {
  dt <- transform(d, E = ifelse(time > t, 0, E), time = pmin(time, t))
  cat(sprintf("  adjusted HR, first %d years: %s\n", t, hr(dt, Surv(time, E) ~ sub + age + stage)))
}
cat(sprintf("  adjusted HR after the third year (n = %d): %s\n", sum(d$time > 3), hr(d[d$time > 3, ], Surv(time, E) ~ sub + age + stage)))
d3 <- transform(d, E = ifelse(time > 3, 0, E), time = pmin(time, 3))
cat(sprintf("  unadjusted HR, first 3 years: %s\n", hr(d3, Surv(time, E) ~ sub)))
