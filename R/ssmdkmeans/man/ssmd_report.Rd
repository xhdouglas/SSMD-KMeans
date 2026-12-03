\name{ssmd_report}
\alias{ssmd_report}
\alias{print.ssmd_report}
\title{SSMD k-means report: figure and tables for a data set}
\description{
Fits SSMD k-means for \eqn{K = 2, \dots, K_{max}}, applies Path 1 (a preset number of subgroups) and Path 2 (the
threshold rule \eqn{\hat K = \max\{K : J(K) \ge c\}}), simulates the no-cluster reference distribution of \eqn{J(K)},
and writes a multi-panel figure and a set of tables.

With known groups, the figure follows Figures 4 and 5 of the paper: (A) first two principal components coloured by
known group, (B) \eqn{J(K)} with the no-cluster reference, (C) maximized SSMD between every pair of known groups, then
consecutive pairs of the Path 2 subgroups on their maximized-SSMD directions (of the Path 1 subgroups if Path 2 finds
none).  Without known groups it follows Figures 7 and 8: (A) principal components coloured by the Path 2 subgroups,
(B) \eqn{J(K)}, (C) the Path 2 subgroups (the closest pair when \eqn{\hat K \ge 3}) and further consecutive pairs; if
Path 2 finds no subgroups and \code{K_preset} is given, consecutive pairs of the Path 1 subgroups.  Variables given in
\code{external} are shown by subgroup in a last panel.
}
\usage{
ssmd_report(X, groups = NULL, name = "Data", K_max = 8, c = 3,
            K_preset = NULL, n_init = 30, seed = 1, refine = TRUE, B = 60,
            cores = 1, pca = NULL, pca_standardize = TRUE, group_order = NULL,
            short_names = NULL, external = NULL,
            external_scale = c("raw", "z"), outdir = NULL, prefix = NULL,
            formats = c("png", "pdf"), res = 300, plot = TRUE, verbose = TRUE)
\method{print}{ssmd_report}(x, ...)
}
\arguments{
\item{X}{data frame or matrix of the numeric variables used to form the subgroups (rows: observations).  Rows with
missing values are dropped.}
\item{groups}{known group of each observation, or the name of a column of \code{X}; \code{NULL} if there are none.}
\item{name}{name of the data set, used in titles and file names.}
\item{K_max}{largest number of clusters examined.  Increase it if \eqn{\hat K = K_{max}}.}
\item{c}{preset SSMD threshold of Path 2 (default 3).}
\item{K_preset}{number of subgroups for Path 1; default the number of known groups (none without known groups).}
\item{n_init}{k-means++ starts in each of the four affine-invariant coordinate systems (\eqn{4 \times} \code{n_init} starts).}
\item{seed}{random seed.}
\item{refine}{greedy single-observation refinement.}
\item{B}{number of simulated no-cluster data sets for the reference distribution of \eqn{J(K)} (0 to skip).}
\item{cores}{cores used for the reference distribution (\code{parallel::mclapply}; ignored on Windows).}
\item{pca}{if given, the subgroups are formed from the first \code{pca} principal components of \code{X}; useful when
\eqn{p} is large relative to \eqn{n} (every cluster needs more than \eqn{p} observations).}
\item{pca_standardize}{standardize the variables before principal components are computed (for \code{pca} and for
panel A).  SSMD k-means itself is affine invariant.}
\item{group_order, short_names}{order of the known groups, and short names used in the figure.}
\item{external}{data frame of variables not used in forming the subgroups (for example marker genes or outcomes),
one row per observation of \code{X}.}
\item{external_scale}{show the external variables on their own scale (\code{"raw"}) or standardized (\code{"z"}).}
\item{outdir}{output folder for the figure, the tables (CSV files, and one Excel workbook if \pkg{openxlsx} is installed) and a text summary.  The default, \code{NULL}, writes no files and draws the figure on the current graphics device.}
\item{prefix}{file-name prefix (default: \code{name}).}
\item{formats}{figure formats, any of \code{"png"} and \code{"pdf"}.}
\item{res}{resolution of the PNG figure (dpi).}
\item{plot}{draw the figure.}
\item{verbose}{report progress and the summary as messages.}
\item{x}{an \code{ssmd_report} object.}
\item{...}{not used.}
}
\value{
An object of class \code{ssmd_report}: a list with \code{J} (\eqn{J(K)}), \code{K_hat}, \code{K_preset}, \code{labels}
(partitions, clusters numbered by majority known group and then by size), \code{null} (reference distribution),
\code{tables} (list of data frames) and \code{files}.  The tables are \code{summary}; with known groups
\code{known_groups} (Table 3 of the paper: minimum maximized SSMD, closest pair, AUC, cross-validated SSMD) and
\code{known_ssmd_matrix}; \code{J_path} (\eqn{J(K)}, cluster sizes, reference mean, SD and 95th percentile, and with
known groups ARI and homogeneity); \code{path1} (Table 4, SSMD k-means only) and \code{path2} (Table 5, SSMD k-means
only); \code{pairwise_ssmd_path1}, \code{pairwise_ssmd_path2}; \code{crosstab_path1}, \code{crosstab_path2} (clusters by
known groups); \code{cluster_profile} (mean and SD of each variable by subgroup); \code{external_by_cluster}; and
\code{assignments}.
}
\author{Xiaohua Douglas Zhang}
\seealso{\code{\link{plot_report}}, \code{\link{ssmd_path}}, \code{\link{null_reference}}}
\examples{
d <- load_example("dermatology")
r <- ssmd_report(d$X, d$groups, name = "Dermatology", n_init = 2, K_max = 4, B = 0,
                 pca_standardize = FALSE, outdir = file.path(tempdir(), "ssmd"), verbose = FALSE)
r
r$tables$path2
}
\keyword{cluster}
