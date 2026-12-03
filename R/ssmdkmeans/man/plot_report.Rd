\name{plot_report}
\alias{plot_report}
\alias{save_report_figure}
\alias{make_tables}
\alias{project_pair}
\title{Figure and tables of an SSMD k-means report}
\description{
\code{plot_report} draws the report figure on the current device and \code{save_report_figure} saves it as PNG or PDF
(by file extension).  \code{make_tables} returns the tables.  \code{project_pair} gives the coordinates of two clusters
on their maximized-SSMD direction, scaled so that the distance between the two cluster means equals their SSMD, and on
the orthogonal direction (in the whitened variables) along which they vary most.
}
\usage{
plot_report(R, external_scale = NULL)
save_report_figure(R, file, res = 300, external_scale = NULL)
make_tables(R)
project_pair(Xw, labels, k, l)
}
\arguments{
\item{R}{an \code{ssmd_report} object.}
\item{external_scale}{\code{"raw"} or \code{"z"}.}
\item{file}{file name ending in \code{.png} or \code{.pdf}.}
\item{res}{resolution of the PNG file (dpi).}
\item{Xw}{whitened data.}
\item{labels}{cluster labels 1..K.}
\item{k, l}{the two clusters.}
}
\value{
\code{plot_report}: the layout of the figure (invisibly).  \code{save_report_figure}: the file name (invisibly).
\code{make_tables}: a named list of data frames (see \code{\link{ssmd_report}}).  \code{project_pair}: a list with
the coordinates \code{x} (maximized-SSMD direction, SSMD units) and \code{y} (orthogonal direction) of the members
of the two clusters, the logical vector \code{m} marking them, and their SSMD \code{beta}.
}
\author{Xiaohua Douglas Zhang}
\examples{
d <- load_example("dermatology")
r <- ssmd_report(d$X, d$groups, K_max = 6, n_init = 2, B = 0, pca_standardize = FALSE,
                 plot = FALSE, verbose = FALSE)
names(make_tables(r))
f <- file.path(tempdir(), "dermatology.png")
save_report_figure(r, f, res = 72)
pp <- project_pair(whiten(r$X), r$labels[["2"]], 1, 2)
pp$beta
unlink(f)
}
\keyword{hplot}
