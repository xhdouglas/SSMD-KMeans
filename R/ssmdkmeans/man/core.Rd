\name{ssmd_kmeans}
\alias{ssmd_kmeans}
\alias{ssmd_path}
\alias{null_reference}
\alias{pairwise_ssmd}
\alias{min_ssmd}
\alias{whiten}
\alias{ics_coords}
\alias{start_frames}
\alias{J_cpp}
\title{SSMD k-means}
\description{
\code{ssmd_kmeans} forms \eqn{K} clusters: affine-invariant k-means++ starts (whitened data and invariant coordinates on
\eqn{K-1}, \eqn{K+1} and \eqn{K+3} components), SSMD assignment with the pooled within-cluster covariance, objective
\eqn{J} = minimum pairwise maximized SSMD with each cluster covariance shrunk toward the pooled covariance
(\eqn{\lambda_k = \min(0.5, p/n_k)}), greedy single-observation refinement and multiple restarts.
\code{ssmd_path} runs it for \eqn{K = 2, \dots, K_{max}} and applies the threshold rule (Path 2).
\code{null_reference} simulates the no-cluster reference distribution of \eqn{J(K)} with the same \eqn{n} and \eqn{p}.
\code{pairwise_ssmd} and \code{min_ssmd} give the maximized SSMD between every pair of clusters of a partition and its
minimum.
}
\usage{
ssmd_kmeans(X, K, n_init = 30, seed = 1, refine = TRUE, whitened = FALSE)
ssmd_path(X, K_max = 8, c = 3, n_init = 30, seed = 1, refine = TRUE, verbose = FALSE)
null_reference(n, p, K_max = 8, B = 60, n_init = 30, seed = 30000000, cores = 1)
pairwise_ssmd(X, labels)
min_ssmd(X, labels)
whiten(X)
ics_coords(Z)
start_frames(Xw, K)
J_cpp(X, labels, K)
}
\arguments{
\item{X}{data matrix (\eqn{n \times p}).}
\item{K}{number of clusters.}
\item{n_init}{starts in each of the four coordinate systems.}
\item{seed}{random seed.}
\item{refine}{greedy refinement.}
\item{whitened}{\code{X} is already whitened.}
\item{K_max}{largest number of clusters.}
\item{c}{SSMD threshold.}
\item{verbose}{print \eqn{J(K)} as it is computed.}
\item{n, p}{number of observations and variables.}
\item{B}{number of simulated data sets.}
\item{cores}{cores (\code{parallel::mclapply}).}
\item{labels}{cluster labels (0-based for \code{J_cpp}).}
\item{Z, Xw}{whitened data.}
}
\value{
\code{ssmd_kmeans}: list(labels = 1..K, J).  \code{ssmd_path}: list(J, K_hat, labels).  \code{null_reference}: a
\eqn{B \times (K_{max}-1)} matrix of \eqn{J(K)}.
}
\author{Xiaohua Douglas Zhang}
\examples{
set.seed(1)
X <- rbind(matrix(rnorm(200), 100), matrix(rnorm(200, 4), 100))
f <- ssmd_kmeans(X, 2, n_init = 2)
f$J
table(f$labels)
}
\keyword{cluster}
