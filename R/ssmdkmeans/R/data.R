# Example data sets used in the paper (Section 4).
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.

#' Example data sets
#'
#' "dermatology": 366 patients, first five principal components of 34 clinical and histopathological features, six
#' known diseases (UCI Machine Learning Repository).  "diabetes": 442 patients, seven baseline measurements, no
#' known groups (Efron et al., 2004).
#' @return list(X = data frame, groups = factor or NULL)
#' @export
load_example <- function(name = c("dermatology", "diabetes")) {
  name <- match.arg(name)
  df <- utils::read.csv(system.file("extdata", paste0(name, ".csv"), package = "ssmdkmeans"), check.names = FALSE)
  lab <- df$label; df$label <- NULL
  if (name == "diabetes") return(list(X = df, groups = NULL))
  lev <- c("psoriasis", "seb. dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pit. rubra pilaris")
  list(X = df, groups = factor(lab, levels = lev))
}
