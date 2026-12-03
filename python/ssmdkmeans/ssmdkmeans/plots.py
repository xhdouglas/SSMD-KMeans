"""Figure of the SSMD k-means report (styles of Figures 4, 5, 7 and 8 of the paper).

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

from . import core
from .style import apply, C, INK, INK2, GRID

MK = ["o", "+", "^", "x", "D", "v", "P", "s", "*", "<", ">", "p", "h", "1"]
LET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _col(k):
    if k < len(C):
        return C[k]
    return matplotlib.colormaps["tab20"](k % 20)


def _scatter(ax, x, y, marker, color, small=14):
    if marker in ("+", "x", "1"):
        ax.scatter(x, y, s=small * 2.0, marker=marker, color=color, alpha=0.9, lw=1.1)
    else:
        ax.scatter(x, y, s=small, marker=marker, color=color, alpha=0.75, lw=0.3, ec="white")


def _lmark(marker, color, **kw):
    if marker in ("+", "x", "1"):
        return Line2D([], [], marker=marker, ls="", color=color, ms=6.5, mew=1.3, **kw)
    return Line2D([], [], marker=marker, ls="", color=color, ms=5.5, **kw)


def project_pair(Xw, labels, K, k, l):
    """Clusters k and l (labels 0..K-1) on their maximized-SSMD direction, scaled so that the distance between the
    two cluster means equals their SSMD, and on the direction orthogonal to it (in the whitened variables) along
    which the two clusters vary most.  Returns (x, y, mask, SSMD)."""
    p = Xw.shape[1]
    sizes, means, covs = core.cluster_stats(Xw, labels, K)
    R = core.reg_cov(covs, sizes, p); A = R[k] + R[l]; d = means[k] - means[l]
    a = np.linalg.solve(A, d); beta = float(np.sqrt(d @ a))
    m = (labels == k) | (labels == l)
    x = (Xw[m] - (means[k] + means[l]) / 2) @ a / np.sqrt(a @ A @ a)
    if p > 1:
        u = a / np.linalg.norm(a); Y = Xw[m] - np.outer(Xw[m] @ u, u); Y = Y - Y.mean(0)
        y = Y @ np.linalg.svd(Y, full_matrices=False)[2][0]
    else:
        y = np.random.default_rng(1).uniform(-1, 1, m.sum())
    return x, y, m, beta


def _cl_label(i, l, R):
    n = int((l == i).sum())
    if R.groups is None:
        return f"cluster {i + 1} (n = {n})"
    vc = pd.Series(R.y[l == i]).value_counts()
    parts = ", ".join(f"{c} {R.short[R.groups.index(g)]}" for g, c in vc.items())
    return f"cluster {i + 1} ({n}: {parts})"


def pair_panel(ax, R, Xw, l, i, j, title):
    """Clusters i and j (0-based) of partition l (0..K-1) on their maximized-SSMD direction (as Figure 3C)."""
    K = int(l.max()) + 1
    x, y, m, b = project_pair(Xw, l, K, i, j)
    if np.mean(x[l[m] == i]) > 0:
        x = -x
    lm = l[m]
    gm = R.y[m] if R.groups is not None else None
    for kk in (i, j):
        if R.groups is None:
            s_ = lm == kk; _scatter(ax, x[s_], y[s_], "o", _col(kk))
        else:
            for gi, g in enumerate(R.groups):
                s_ = (lm == kk) & (gm == g)
                if s_.any():
                    _scatter(ax, x[s_], y[s_], MK[gi % len(MK)], _col(kk))
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_title(title.format(b=b), loc="left")
    h = [Line2D([], [], color=_col(kk), marker="o", ls="", ms=5, label=_cl_label(kk, l, R)) for kk in (i, j)]
    if R.groups is not None:
        h += [_lmark(MK[gi % len(MK)], INK2, label=f"known: {R.short[gi]}") for gi, g in enumerate(R.groups) if (gm == g).any()]
    one = R.groups is None or len(h) <= 4 or max(len(z.get_label()) for z in h) > 52
    ax.legend(handles=h, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1 if one else 2,
              frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_xlabel("Maximized-SSMD direction (SSMD units)", fontsize=8.5)
    ax.set_ylabel("Orthogonal to the maximized-SSMD direction", fontsize=8.5)
    ax.set_yticks([])
    return b


def jk_panel(ax, R, letter="B"):
    """J(K) of SSMD k-means with the no-cluster reference (mean +/- 2 SD), the threshold c, Path 1 (square) and
    Path 2 (circle)."""
    KS = np.array(R.J.index, int); J = R.J.to_numpy(float)
    ok = np.isfinite(J)
    lo = 2.0
    if R.null is not None:
        N = np.where(np.isfinite(R.null), R.null, np.nan)
        m0 = np.nanmean(N, 0); s0 = np.nanstd(N, 0, ddof=1)
        ax.fill_between(KS, m0 - 2 * s0, m0 + 2 * s0, color=GRID, lw=0)
        ax.plot(KS, m0, "--", color=INK2, lw=1)
        lo = min(lo, float(np.nanmin(m0 - 2 * s0)))
    ax.axhline(R.c, color=C[1], lw=1.2, ls=(0, (5, 3)))
    ax.plot(KS[ok], J[ok], "-o", color=C[0], lw=2, ms=4.5, zorder=3)
    for K, v in zip(KS[ok], J[ok]):
        ax.text(K + 0.1, v + 0.1, f"{v:.2f}", fontsize=7)
    txt = []
    if R.K_preset and np.isfinite(R.J.get(R.K_preset, np.nan)):
        ax.plot([R.K_preset], [R.J[R.K_preset]], "s", ms=11, mfc="none", mec=INK, mew=1.3, zorder=4)
        txt.append(f"Path 1: preset K = {R.K_preset}")
    if R.K_hat > 1:
        ax.plot([R.K_hat], [R.J[R.K_hat]], "o", ms=12, mfc="none", mec=C[1], mew=1.6, zorder=4)
    txt.append(f"Path 2: K̂ = {R.K_hat}" + ("" if R.K_hat > 1 else " (no subgroups)"))
    ax.text(0.97, 0.96, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=8)
    lo = min(lo, float(np.nanmin(J[ok])) if ok.any() else lo)
    ax.set_ylim(lo - 0.15, max(float(np.nanmax(J[ok])) + 0.8 if ok.any() else 0, R.c + 0.6))
    ax.set_xticks(KS)
    ax.set_xlabel("Number of clusters K"); ax.set_ylabel("J(K)")
    ax.set_title(f"{letter}. J(K) of SSMD k-means", loc="left")
    h = [Line2D([], [], color=C[0], marker="o", lw=2, ms=4.5, label="J(K), SSMD k-means")]
    if R.null is not None:
        h.append(Patch(color=GRID, label=f"No-cluster reference (mean ± 2 SD, {len(R.null)} data sets)"))
    h.append(Line2D([], [], color=C[1], ls=(0, (5, 3)), lw=1.2, label=f"Preset SSMD c = {R.c:g}"))
    ax.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)


def matrix_panel(ax, R, letter="C"):
    """Maximized SSMD between every pair of known groups (orange: below c)."""
    Mx = R.tables["known_ssmd_matrix"].to_numpy(float); k = len(Mx)
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", C[0]])
    ax.imshow(np.where(np.eye(k, dtype=bool), np.nan, Mx), cmap=cmap, vmin=0, vmax=max(8.0, float(np.nanmax(Mx))))
    ax.grid(False)
    fs = 10 if k <= 3 else (8 if k <= 6 else 6.5)
    for i in range(k):
        for j in range(k):
            if i != j and np.isfinite(Mx[i, j]):
                low = Mx[i, j] < R.c
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=fs,
                        color=C[1] if low else INK, fontweight="bold" if low else "normal")
    ax.set_xticks(range(k)); ax.set_xticklabels(R.short, fontsize=8, rotation=0 if k <= 6 else 45)
    ax.set_yticks(range(k)); ax.set_yticklabels(R.short, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{letter}. Maximized SSMD between known groups\n(orange: below {R.c:g})", loc="left")


def pc_panel(ax, R, l=None, letter="A"):
    """First two principal components: coloured by known group, by the subgroups l (0..K-1), or grey."""
    T = R.pc_scores; n, p = R.X.shape
    if R.groups is not None:
        for gi, g in enumerate(R.groups):
            m = R.y == g; _scatter(ax, T[m, 0], T[m, 1], MK[gi % len(MK)], _col(gi), small=12)
        ax.legend(handles=[_lmark(MK[gi % len(MK)], _col(gi), label=f"{g} ({(R.y == g).sum()})") for gi, g in enumerate(R.groups)],
                  title="Known group", fontsize=7, title_fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=2, frameon=False)
        sub = f"min SSMD of known groups = {R.tables['known_groups']['min_SSMD'].iloc[0]:.2f}"
    elif l is not None:
        K = int(l.max()) + 1
        for k in range(K):
            m = l == k; _scatter(ax, T[m, 0], T[m, 1], "o", _col(k), small=12)
        ax.legend(handles=[_lmark("o", _col(k), label=f"Path 2 cluster {k + 1} ({(l == k).sum()})") for k in range(K)],
                  fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        sub = "no known groups"
    else:
        _scatter(ax, T[:, 0], T[:, 1], "o", INK2, small=10)
        sub = "no known groups"
    ax.set_title(f"{letter}. {R.name} (n = {n}, p = {p})\n{sub}", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(R.pc_labels[0]); ax.set_ylabel(R.pc_labels[1])


def external_panel(ax, R, l, letter, scale="raw"):
    """Variables not used in forming the subgroups, by subgroup (as Figure 8D)."""
    E = R.external.apply(pd.to_numeric, errors="coerce")
    if scale == "z":
        E = (E - E.mean()) / E.std(ddof=1)
    K = int(l.max()) + 1; V = list(E.columns); w = min(0.34, 0.8 / K)
    for k in range(K):
        data = [E[v].to_numpy()[(l == k) & E[v].notna().to_numpy()] for v in V]
        pos = np.arange(len(V)) + (k - (K - 1) / 2) * w * 1.15
        bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        for bx in bp["boxes"]:
            bx.set_facecolor(_col(k)); bx.set_alpha(0.8); bx.set_edgecolor("white")
        for gi, d in enumerate(data):
            ax.scatter(np.random.default_rng(gi + 10 * k).normal(pos[gi], w / 7.5, len(d)), d, s=3, c=INK2, alpha=0.25, lw=0)
    ax.set_xticks(range(len(V)), V, rotation=0 if len(V) <= 10 else 45)
    ax.set_xlim(-0.6, len(V) - 0.4)
    ax.set_ylabel("Standardized value" if scale == "z" else "Value")
    ax.legend(handles=[Line2D([], [], color=_col(k), marker="s", ls="", ms=7, label=f"cluster {k + 1} (n = {(l == k).sum()})") for k in range(K)],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1 if len(V) <= 10 else -0.22), frameon=False, ncol=min(K, 4))
    ax.set_title(f"{letter}. Variables not used in forming the subgroups, by subgroup", loc="left")


def plot_report(R, external_scale="raw"):
    """Draw the report figure for an :class:`SSMDReport` and return the matplotlib Figure.

    Known groups (Figures 4 and 5): A principal components by known group, B J(K), C maximized SSMD between known
    groups, then consecutive pairs of the Path 2 subgroups (of the Path 1 subgroups if Path 2 finds none).
    No known groups (Figures 7 and 8): A principal components by Path 2 subgroup, B J(K), C the Path 2 subgroups
    (the closest pair when K-hat >= 3), then consecutive pairs; when Path 2 finds no subgroups and K is preset,
    consecutive pairs of the Path 1 subgroups.  With external variables, a last row shows them by subgroup."""
    apply()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
    labelled = R.groups is not None
    Xw = core.whiten(R.X)
    if R.K_hat > 1:
        Kc, tag, path = R.K_hat, f"Path 2 (K̂ = {R.K_hat})", 2
    elif R.K_preset and R.K_preset in R.labels:
        Kc, tag, path = R.K_preset, f"Path 1 (preset K = {R.K_preset})", 1
    else:
        Kc, tag, path = None, None, None
    l = R.labels[Kc] - 1 if Kc else None
    ext = R.external is not None and l is not None
    if labelled:
        top_c = "matrix"
        npairs = Kc - 1 if Kc else 0
        pc = 2 if len(R.groups) > 3 else (4 if npairs >= 4 else 3)
        first = 3
    elif path == 2:
        top_c = "pair"
        npairs = (Kc - 1) if Kc >= 3 else 0
        pc = 3; first = 3
    else:
        top_c = None
        npairs = (Kc - 1) if path == 1 else 0
        pc = 2; first = 2
    ntop = 3 if top_c else 2
    nrows = 1 + int(np.ceil(npairs / pc)) + int(ext)
    width = 12.6 if (ntop == 3 or pc >= 3) else 10.4
    if pc == 4:
        width = 14.5
    heights = [1.0] + [1.0] * (nrows - 1 - int(ext)) + ([0.85] if ext else [])
    fig = plt.figure(figsize=(width, 4.9 * sum(heights) + 0.2 * (nrows - 1)))
    outer = fig.add_gridspec(nrows, 1, hspace=0.62 if nrows > 1 else 0.3, height_ratios=heights)
    top = outer[0].subgridspec(1, ntop, wspace=0.28)
    # A
    pc_panel(fig.add_subplot(top[0, 0]), R, None if labelled or path != 2 else l, "A")
    # B
    jk_panel(fig.add_subplot(top[0, 1]), R, "B")
    # C
    if top_c == "matrix":
        matrix_panel(fig.add_subplot(top[0, 2]), R, "C")
    elif top_c == "pair":
        M = R.tables["pairwise_ssmd_path2"].to_numpy(float)
        iu = np.triu_indices(Kc, 1); q = int(np.argmin(M[iu])); i, j = iu[0][q], iu[1][q]
        t = (f"C. {tag}: clusters 1 vs 2\n" if Kc == 2 else f"C. {tag}: closest pair, clusters {i + 1} vs {j + 1}\n") + "SSMD = {b:.2f}"
        pair_panel(fig.add_subplot(top[0, 2]), R, Xw, l, i, j, t)
    # consecutive pairs
    nxt = first
    for q in range(npairs):
        r = 1 + q // pc
        ax = fig.add_subplot(outer[r].subgridspec(1, pc, wspace=0.18 if pc == 2 else 0.28)[0, q % pc])
        pair_panel(ax, R, Xw, l, q, q + 1, f"{LET[nxt]}. {tag}: clusters {q + 1} vs {q + 2}\n" + "SSMD = {b:.2f}")
        nxt += 1
    if ext:
        ax = fig.add_subplot(outer[nrows - 1].subgridspec(1, 1)[0, 0])
        external_panel(ax, R, l, LET[nxt], external_scale)
    return fig
