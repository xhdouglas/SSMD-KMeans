# Figure of the SSMD k-means report (styles of Figures 4, 5, 7 and 8 of the paper), in base R graphics.
#
# Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.

PAL <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6a4fd1")
INK <- "#1f1f1f"; INK2 <- "#4d4d4d"; GRIDC <- "#e4e4e1"
PCH <- c(16, 3, 17, 4, 18, 25, 8, 15, 1, 2, 5, 0, 11, 13)
# "K-hat" and "plus-minus": Unicode on Cairo devices, ASCII otherwise
KH <- function() if (isTRUE(getOption("ssmdkmeans.unicode", TRUE))) "K\u0302" else "K-hat"
PM <- function() if (isTRUE(getOption("ssmdkmeans.unicode", TRUE))) "\u00b1" else "+/-"
col_k <- function(k) if (k <= length(PAL)) PAL[k] else grDevices::hcl.colors(20, "Dark 3")[(k - 1) %% 20 + 1]
pch_g <- function(g) PCH[(g - 1) %% length(PCH) + 1]
pts <- function(x, y, pch, col, cex = 0.75) {
  graphics::points(x, y, pch = pch, col = grDevices::adjustcolor(col, 0.8), bg = grDevices::adjustcolor(col, 0.8),
                   cex = if (pch %in% c(3, 4, 8)) cex * 1.15 else cex, lwd = if (pch %in% c(3, 4, 8)) 1.1 else 1)
}
ptitle <- function(txt) graphics::title(main = txt, adj = 0, cex.main = 0.95, font.main = 1, line = 0.6)
gridlines <- function(x = TRUE, y = TRUE) {
  u <- graphics::par("usr")
  if (x) graphics::abline(v = pretty(u[1:2]), col = GRIDC, lwd = 0.8)
  if (y) graphics::abline(h = pretty(u[3:4]), col = GRIDC, lwd = 0.8)
}
# legend centred below the plotting region
below <- function(..., inset = 0.2, ncol = 1, cex = 0.62) {
  u <- graphics::par("usr"); h <- u[4] - u[3]
  graphics::legend(x = mean(u[1:2]), y = u[3] - inset * h, xjust = 0.5, yjust = 1, xpd = NA, bty = "n", ncol = ncol,
                   cex = cex, ...)
}

#' Clusters k and l on their maximized-SSMD direction and the orthogonal direction of largest spread
#' @export
project_pair <- function(Xw, labels, k, l) {
  local_rng()
  K <- max(labels); s <- cluster_reg(Xw, labels, K)
  A <- s$R[[k]] + s$R[[l]]; d <- s$means[k, ] - s$means[l, ]
  a <- solve(A, d); beta <- sqrt(sum(d * a))
  m <- labels == k | labels == l
  x <- as.vector(sweep(Xw[m, , drop = FALSE], 2, (s$means[k, ] + s$means[l, ]) / 2) %*% a) / sqrt(sum(a * (A %*% a)))
  if (ncol(Xw) > 1) {
    u <- a / sqrt(sum(a^2)); Y <- Xw[m, , drop = FALSE] - outer(as.vector(Xw[m, , drop = FALSE] %*% u), u)
    Y <- scale(Y, scale = FALSE); y <- as.vector(Y %*% svd(Y)$v[, 1])
  } else {
    set.seed(1); y <- stats::runif(sum(m), -1, 1)
  }
  list(x = x, y = y, m = m, beta = beta)
}

cl_label <- function(R, l, i) {
  n <- sum(l == i)
  if (is.null(R$groups)) return(sprintf("cluster %d (n = %d)", i, n))
  t <- sort(table(R$y[l == i]), decreasing = TRUE)
  sprintf("cluster %d (%d: %s)", i, n, paste(t, R$short[match(names(t), R$groups)], collapse = ", "))
}

pair_panel <- function(R, Xw, l, i, j, title) {
  pp <- project_pair(Xw, l, i, j); x <- pp$x; y <- pp$y; lm <- l[pp$m]
  if (mean(x[lm == i]) > 0) x <- -x
  graphics::plot(x, y, type = "n", axes = FALSE, xlab = "", ylab = "")
  gridlines(y = FALSE); graphics::axis(1, cex.axis = 0.8, col = INK2, col.axis = INK2); graphics::box(bty = "l", col = INK2)
  gm <- if (!is.null(R$groups)) R$y[pp$m] else NULL
  for (kk in c(i, j)) {
    if (is.null(R$groups)) {
      s <- lm == kk; pts(x[s], y[s], 16, col_k(kk))
    } else for (gi in seq_along(R$groups)) {
      s <- lm == kk & gm == R$groups[gi]; if (any(s)) pts(x[s], y[s], pch_g(gi), col_k(kk))
    }
  }
  graphics::abline(v = 0, col = INK2, lty = 3)
  ptitle(sub("\\{b\\}", sprintf("%.2f", pp$beta), title))
  graphics::mtext("Maximized-SSMD direction (SSMD units)", side = 1, line = 2.1, cex = 0.62)
  graphics::mtext("Orthogonal to the maximized-SSMD direction", side = 2, line = 0.8, cex = 0.62)
  lab <- c(cl_label(R, l, i), cl_label(R, l, j)); pc <- c(16, 16); cc <- c(col_k(i), col_k(j))
  if (!is.null(R$groups)) {
    pres <- which(R$groups %in% unique(gm))
    lab <- c(lab, paste("known:", R$short[pres])); pc <- c(pc, pch_g(pres)); cc <- c(cc, rep(INK2, length(pres)))
  }
  one <- is.null(R$groups) || length(lab) <= 4 || max(nchar(lab)) > 52
  below(legend = lab, pch = pc, col = cc, pt.bg = cc, ncol = if (one) 1 else 2, inset = 0.19)
  invisible(pp$beta)
}

jk_panel <- function(R, letter = "B") {
  Ks <- as.integer(names(R$J)); J <- unname(R$J); ok <- is.finite(J)
  lo <- 2; hi <- max(c(J[ok] + 0.8, R$c + 0.6))
  if (!is.null(R$null)) {
    N <- R$null; N[!is.finite(N)] <- NA; m0 <- colMeans(N, na.rm = TRUE); s0 <- apply(N, 2, stats::sd, na.rm = TRUE)
    lo <- min(lo, m0 - 2 * s0, na.rm = TRUE)
  }
  lo <- min(lo, J[ok]) - 0.15
  graphics::plot(Ks, J, type = "n", ylim = c(lo, hi), xlim = range(Ks) + c(-0.2, 0.3), axes = FALSE, xlab = "", ylab = "")
  gridlines(); graphics::box(bty = "l", col = INK2)
  graphics::axis(1, at = Ks, cex.axis = 0.8, col = INK2, col.axis = INK2); graphics::axis(2, las = 1, cex.axis = 0.8, col = INK2, col.axis = INK2)
  if (!is.null(R$null)) {
    graphics::polygon(c(Ks, rev(Ks)), c(m0 - 2 * s0, rev(m0 + 2 * s0)), col = GRIDC, border = NA)
    graphics::lines(Ks, m0, lty = 2, col = INK2)
  }
  graphics::abline(h = R$c, col = PAL[2], lty = 2, lwd = 1.3)
  graphics::lines(Ks[ok], J[ok], type = "o", pch = 16, col = PAL[1], lwd = 2, cex = 0.8)
  graphics::text(Ks[ok] + 0.08, J[ok] + 0.1, sprintf("%.2f", J[ok]), cex = 0.6, adj = c(0, 0))
  txt <- character(0)
  if (!is.null(R$K_preset) && is.finite(Jof(R, R$K_preset))) {
    graphics::points(R$K_preset, Jof(R, R$K_preset), pch = 0, cex = 2.2, col = INK, lwd = 1.3)
    txt <- c(txt, sprintf("Path 1: preset K = %d", R$K_preset))
  }
  if (R$K_hat > 1) graphics::points(R$K_hat, Jof(R, R$K_hat), pch = 1, cex = 2.6, col = PAL[2], lwd = 1.6)
  txt <- c(txt, sprintf("Path 2: %s = %d%s", KH(), R$K_hat, if (R$K_hat > 1) "" else " (no subgroups)"))
  u <- graphics::par("usr")
  graphics::text(u[2] - 0.03 * (u[2] - u[1]), u[4] - 0.04 * (u[4] - u[3]), paste(txt, collapse = "\n"), adj = c(1, 1), cex = 0.68)
  graphics::mtext("Number of clusters K", side = 1, line = 2.1, cex = 0.68); graphics::mtext("J(K)", side = 2, line = 2.4, cex = 0.68)
  ptitle(sprintf("%s. J(K) of SSMD k-means", letter))
  lab <- c("J(K), SSMD k-means", sprintf("Preset SSMD c = %g", R$c)); lt <- c(1, 2); pc <- c(16, NA); cc <- c(PAL[1], PAL[2])
  fill <- c(NA, NA); bord <- c(NA, NA); lw <- c(2, 1.3)
  if (!is.null(R$null)) {
    lab <- c(lab[1], sprintf("No-cluster reference (mean %s 2 SD, %d data sets)", PM(), nrow(R$null)), lab[2])
    lt <- c(1, NA, 2); pc <- c(16, NA, NA); cc <- c(PAL[1], NA, PAL[2]); fill <- c(NA, GRIDC, NA); bord <- c(NA, NA, NA); lw <- c(2, NA, 1.3)
  }
  below(legend = lab, lty = lt, pch = pc, col = cc, fill = fill, border = bord, lwd = lw, inset = 0.2, ncol = 1)
}

matrix_panel <- function(R, letter = "C") {
  M <- as.matrix(R$tables$known_ssmd_matrix); k <- nrow(M)
  ramp <- grDevices::colorRamp(c("#ffffff", PAL[1])); vmax <- max(8, M, na.rm = TRUE)
  graphics::plot.new(); graphics::plot.window(c(0.5, k + 0.5), c(k + 0.5, 0.5), asp = 1)
  for (i in seq_len(k)) for (j in seq_len(k)) if (i != j && is.finite(M[i, j])) {
    cl <- ramp(min(M[i, j] / vmax, 1)); graphics::rect(j - 0.5, i - 0.5, j + 0.5, i + 0.5, col = grDevices::rgb(cl[1], cl[2], cl[3], maxColorValue = 255), border = NA)
    low <- M[i, j] < R$c
    graphics::text(j, i, sprintf("%.2f", M[i, j]), cex = if (k <= 3) 0.85 else if (k <= 6) 0.68 else 0.55,
                   col = if (low) PAL[2] else INK, font = if (low) 2 else 1)
  }
  graphics::axis(1, at = seq_len(k), labels = R$short, tick = FALSE, cex.axis = 0.7, line = -0.6, las = if (k <= 6) 1 else 2)
  graphics::axis(2, at = seq_len(k), labels = R$short, tick = FALSE, cex.axis = 0.7, las = 1, line = -0.6)
  ptitle(sprintf("%s. Maximized SSMD between known groups\n(orange: below %g)", letter, R$c))
}

pc_panel <- function(R, l = NULL, letter = "A") {
  T <- R$pc_scores; n <- nrow(R$X); p <- ncol(R$X)
  graphics::plot(T[, 1], T[, 2], type = "n", axes = FALSE, xlab = "", ylab = ""); graphics::box(bty = "l", col = INK2)
  graphics::mtext(R$pc_labels[1], side = 1, line = 0.8, cex = 0.68); graphics::mtext(R$pc_labels[2], side = 2, line = 0.8, cex = 0.68)
  if (!is.null(R$groups)) {
    for (gi in seq_along(R$groups)) { m <- R$y == R$groups[gi]; pts(T[m, 1], T[m, 2], pch_g(gi), col_k(gi), 0.7) }
    cc <- sapply(seq_along(R$groups), col_k)
    below(legend = sprintf("%s (%d)", R$groups, as.vector(table(factor(R$y, levels = R$groups)))), pch = pch_g(seq_along(R$groups)),
          col = cc, pt.bg = cc, ncol = 2, inset = 0.1, title = "Known group")
    sub <- sprintf("min SSMD of known groups = %.2f", R$tables$known_groups$min_SSMD)
  } else if (!is.null(l)) {
    K <- max(l)
    for (k in seq_len(K)) { m <- l == k; pts(T[m, 1], T[m, 2], 16, col_k(k), 0.7) }
    cc <- sapply(seq_len(K), col_k)
    below(legend = sprintf("Path 2 cluster %d (%d)", seq_len(K), tabulate(l, K)), pch = 16, col = cc, ncol = 2, inset = 0.1)
    sub <- "no known groups"
  } else {
    pts(T[, 1], T[, 2], 16, INK2, 0.6); sub <- "no known groups"
  }
  ptitle(sprintf("%s. %s (n = %d, p = %d)\n%s", letter, R$name, n, p, sub))
}

external_panel <- function(R, l, letter, scale = "raw") {
  local_rng()
  E <- as.data.frame(lapply(R$external, function(v) suppressWarnings(as.numeric(v))), check.names = FALSE)
  if (scale == "z") E <- as.data.frame(scale(E), check.names = FALSE)
  K <- max(l); V <- names(E); w <- min(0.34, 0.8 / K)
  rng <- range(unlist(E), na.rm = TRUE)
  graphics::plot(NA, xlim = c(0.4, length(V) + 0.6), ylim = rng, axes = FALSE, xlab = "", ylab = "")
  gridlines(x = FALSE); graphics::box(bty = "l", col = INK2)
  graphics::axis(2, las = 1, cex.axis = 0.8, col = INK2, col.axis = INK2)
  graphics::axis(1, at = seq_along(V), labels = V, cex.axis = 0.8, col = INK2, col.axis = INK2, las = if (length(V) <= 10) 1 else 2)
  for (k in seq_len(K)) {
    pos <- seq_along(V) + (k - (K + 1) / 2) * w * 1.15
    dat <- lapply(V, function(v) { x <- E[[v]][l == k]; x[!is.na(x)] })
    graphics::boxplot(dat, at = pos, boxwex = w, add = TRUE, axes = FALSE, outline = FALSE, col = grDevices::adjustcolor(col_k(k), 0.8),
                      border = INK, medcol = INK, whisklty = 1, staplelwd = 1)
    set.seed(k)
    for (g in seq_along(V)) graphics::points(stats::rnorm(length(dat[[g]]), pos[g], w / 7.5), dat[[g]], pch = 16, cex = 0.2,
                                             col = grDevices::adjustcolor(INK2, 0.3))
  }
  graphics::mtext(if (scale == "z") "Standardized value" else "Value", side = 2, line = 2.4, cex = 0.68)
  ptitle(sprintf("%s. Variables not used in forming the subgroups, by subgroup", letter))
  below(legend = sprintf("cluster %d (n = %d)", seq_len(K), tabulate(l, K)), pch = 15, col = sapply(seq_len(K), col_k), pt.cex = 1.4,
        ncol = min(K, 4), inset = if (length(V) <= 10) 0.1 else 0.25)
}

# layout of the figure: list(mat, widths, heights, ...)
report_layout <- function(R) {
  labelled <- !is.null(R$groups)
  if (R$K_hat > 1) { Kc <- R$K_hat; tag <- sprintf("Path 2 (%s = %d)", KH(), Kc); path <- 2
  } else if (!is.null(R$K_preset) && !is.null(R$labels[[as.character(R$K_preset)]])) { Kc <- R$K_preset; tag <- sprintf("Path 1 (preset K = %d)", Kc); path <- 1
  } else { Kc <- NA; tag <- NA; path <- 0 }
  if (labelled) { top_c <- "matrix"; npairs <- if (is.na(Kc)) 0 else Kc - 1; pc <- if (length(R$groups) > 3) 2 else if (npairs >= 4) 4 else 3
  } else if (path == 2) { top_c <- "pair"; npairs <- if (Kc >= 3) Kc - 1 else 0; pc <- 3
  } else { top_c <- "none"; npairs <- if (path == 1) Kc - 1 else 0; pc <- 2 }
  ntop <- if (top_c == "none") 2 else 3
  ext <- !is.null(R$external) && !is.na(Kc)
  list(Kc = Kc, tag = tag, path = path, top_c = top_c, npairs = npairs, pc = pc, ntop = ntop, ext = ext,
       nrows = 1 + ceiling(npairs / pc) + ext)
}

#' Draw the report figure on the current device
#'
#' Known groups (Figures 4 and 5 of the paper): A principal components by known group, B J(K), C maximized SSMD
#' between known groups, then consecutive pairs of the Path 2 subgroups (of the Path 1 subgroups if Path 2 finds
#' none).  No known groups (Figures 7 and 8): A principal components by Path 2 subgroup, B J(K), C the Path 2
#' subgroups (the closest pair when K-hat >= 3), then consecutive pairs; when Path 2 finds no subgroups and K is
#' preset, consecutive pairs of the Path 1 subgroups.  With external variables, a last row shows them by subgroup.
#' @export
plot_report <- function(R, external_scale = NULL) {
  if (is.null(external_scale)) external_scale <- if (is.null(R$external_scale)) "raw" else R$external_scale
  L <- report_layout(R)
  ncols <- if (L$ntop == L$pc) L$ntop else L$ntop * L$pc
  rows <- list(rep(seq_len(L$ntop), each = ncols / L$ntop)); id <- L$ntop
  for (r in seq_len(ceiling(L$npairs / L$pc))) {
    q <- seq_len(L$pc) + (r - 1) * L$pc; v <- ifelse(q <= L$npairs, id + q - (r - 1) * L$pc, 0)
    rows[[length(rows) + 1]] <- rep(v, each = ncols / L$pc); id <- id + sum(q <= L$npairs)
  }
  if (L$ext) rows[[length(rows) + 1]] <- rep(id + 1, ncols)
  graphics::layout(do.call(rbind, rows), heights = c(rep(1, length(rows) - L$ext), if (L$ext) 0.85))
  op <- graphics::par(mar = c(9.5, 3.6, 3.2, 1.2), mgp = c(2, 0.6, 0), tcl = -0.3, family = "sans", cex = 0.9)
  on.exit(graphics::par(op))
  Xw <- whiten(R$X); l <- if (is.na(L$Kc)) NULL else R$labels[[as.character(L$Kc)]]
  graphics::par(mar = c(9.5, 2.2, 3.2, 1.2)); pc_panel(R, if (is.null(R$groups) && L$path == 2) l else NULL, "A")
  graphics::par(mar = c(9.5, 3.8, 3.2, 1.2)); jk_panel(R, "B")
  if (L$top_c == "matrix") { graphics::par(mar = c(9.5, 3.5, 3.2, 1)); matrix_panel(R, "C") }
  if (L$top_c == "pair") {
    M <- as.matrix(R$tables$pairwise_ssmd_path2); M[lower.tri(M, diag = TRUE)] <- Inf
    ij <- which(M == min(M), arr.ind = TRUE)[1, ]
    t <- if (L$Kc == 2) sprintf("C. %s: clusters 1 vs 2\nSSMD = {b}", L$tag) else sprintf("C. %s: closest pair, clusters %d vs %d\nSSMD = {b}", L$tag, ij[1], ij[2])
    graphics::par(mar = c(9.5, 2.2, 3.2, 1.2)); pair_panel(R, Xw, l, ij[1], ij[2], t)
  }
  first <- if (L$top_c == "none") 2 else 3
  graphics::par(mar = c(8.5, 2.2, 3.2, 1.2))
  for (q in seq_len(L$npairs)) pair_panel(R, Xw, l, q, q + 1, sprintf("%s. %s: clusters %d vs %d\nSSMD = {b}", LETTERS[first + q], L$tag, q, q + 1))
  if (L$ext) { graphics::par(mar = c(6, 4, 3.2, 1.2)); external_panel(R, l, LETTERS[first + L$npairs + 1], external_scale) }
  invisible(L)
}

#' Save the report figure (PNG or PDF, by file extension)
#' @export
save_report_figure <- function(R, file, res = 300, external_scale = NULL) {
  L <- report_layout(R)
  width <- if (L$pc == 4) 14.5 else if (L$ntop == 3 || L$pc >= 3) 12.6 else 10.4
  height <- 5.2 + 4.7 * (L$nrows - 1 - L$ext) + if (L$ext) 4.4 else 0
  cairo <- isTRUE(capabilities("cairo"))
  if (grepl("\\.pdf$", file, ignore.case = TRUE)) {
    if (cairo) grDevices::cairo_pdf(file, width = width, height = height, pointsize = 11)
    else grDevices::pdf(file, width = width, height = height, pointsize = 11, encoding = "ISOLatin1")
  } else {
    if (cairo) grDevices::png(file, width = width, height = height, units = "in", res = res, pointsize = 11, type = "cairo")
    else grDevices::png(file, width = width, height = height, units = "in", res = res, pointsize = 11)
  }
  old <- options(ssmdkmeans.unicode = cairo)
  on.exit({ grDevices::dev.off(); options(old) })
  plot_report(R, external_scale)
  invisible(file)
}
