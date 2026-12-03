\name{ssmdkmeans-package}
\alias{ssmdkmeans-package}
\alias{ssmdkmeans}
\docType{package}
\title{SSMD k-Means: Discovering Separable Subgroups and Their Number}
\description{
SSMD k-means clusters data so that every pair of subgroups is separated by an optimal linear score, measured by the
strictly standardized mean difference (SSMD).  Path 1 forms a preset number of subgroups and reports which pairs can
be discriminated; Path 2 finds the largest number of subgroups whose every pair reaches a preset SSMD \eqn{c}, such as
3, and concludes that there are none when no partition qualifies.  \code{\link{ssmd_report}} applies the method to a
data set and writes a figure and tables.
}
\details{
Version 1.1.0, December 1, 2026.
}
\author{Xiaohua Douglas Zhang, Department of Biostatistics, College of Public Health, University of Kentucky,
Lexington, KY 40536, USA.  Maintainer: Xiaohua Douglas Zhang <douglas.zhang@uky.edu>}
\references{
Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
}
\keyword{package}
\keyword{cluster}
