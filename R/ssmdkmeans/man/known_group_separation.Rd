\name{known_group_separation}
\alias{known_group_separation}
\alias{ari}
\alias{homogeneity}
\title{Separation of known groups, and agreement of a partition with them}
\description{
\code{known_group_separation} computes the maximized SSMD between every pair of known groups (group means and
unshrunk covariance matrices), its minimum, AUC = \eqn{\Phi}(minimum SSMD), and the cross-validated minimum SSMD (Table
3 of the paper).  \code{ari} is the adjusted Rand index; \code{homogeneity} is the homogeneity of a partition with
respect to known groups (Rosenberg and Hirschberg, 2007): 1 when every cluster contains members of a single known group.
}
\usage{
known_group_separation(X, y, groups = NULL, folds = 10, seed = 1)
ari(a, b)
homogeneity(groups, clusters)
}
\arguments{
\item{X}{data matrix.}
\item{y}{known group of each observation.}
\item{groups}{order of the known groups (in \code{known_group_separation}); known group of each observation (in \code{homogeneity}).}
\item{folds}{number of cross-validation folds.}
\item{seed}{random seed for the folds.}
\item{a, b, clusters}{partitions.}
}
\value{\code{known_group_separation}: list(matrix, min, pair, AUC, CV).}
\author{Xiaohua Douglas Zhang}
\references{
Rosenberg, A. and Hirschberg, J. (2007). V-measure: a conditional entropy-based external cluster evaluation measure.
Proceedings of the 2007 Joint Conference on Empirical Methods in Natural Language Processing and Computational
Natural Language Learning (EMNLP-CoNLL), 410--420.
}
\examples{
d <- load_example("dermatology")
s <- known_group_separation(d$X, d$groups, levels(d$groups))
round(s$matrix, 2)
s$min; s$AUC
cl <- ssmd_kmeans(d$X, 2, n_init = 2)$labels
ari(d$groups, cl); homogeneity(d$groups, cl)
}
\keyword{cluster}
