\name{load_example}
\alias{load_example}
\title{Example data sets}
\description{
\code{"dermatology"}: 366 patients, the first five principal components of 34 clinical and histopathological features,
six known diseases (UCI Machine Learning Repository, Dermatology data).  \code{"diabetes"}: 442 patients, seven
baseline measurements (age, BMI, mean arterial pressure, total cholesterol, HDL, log triglycerides, glucose), no known
groups (Efron et al., 2004).
}
\usage{load_example(name = c("dermatology", "diabetes"))}
\arguments{\item{name}{data set.}}
\value{list(X = data frame, groups = factor, or \code{NULL} without known groups).}
\source{
Dermatology: UCI Machine Learning Repository, \url{https://archive.ics.uci.edu/dataset/33/dermatology}, licensed
under CC BY 4.0 (original owners N. Ilter and H. A. Guvenir); Guvenir, H. A., Demiroz, G. and Ilter, N. (1998).
Learning differential diagnosis of erythemato-squamous diseases using voting feature intervals. \emph{Artificial
Intelligence in Medicine}, 13, 147--165.  The first five principal components of the 34 standardized features (the
8 missing ages replaced by the median age) are distributed here.  Diabetes: Efron, B., Hastie, T., Johnstone, I. and
Tibshirani, R. (2004). Least angle regression. \emph{The Annals of Statistics}, 32(2), 407--499,
\doi{10.1214/009053604000000067}; seven of the ten baseline variables.
}
\author{Xiaohua Douglas Zhang}
\examples{
d <- load_example("dermatology")
dim(d$X); table(d$groups)
}
\keyword{datasets}
