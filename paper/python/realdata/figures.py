"""Figures 3-7 of the manuscript (Section 4), one per data set; Figure 8 (breast cancer) is drawn by figure8_brca.py.

Top row:  A  first two principal components (colour/marker = known group; unlabelled data: no groups)
          B  J(K) of SSMD k-means with the no-cluster reference (same n, p), c = 3, Path 1 (square), Path 2 (circle)
          C  closest pair of subgroups on its maximized-SSMD direction (Path 2 partition; Path 1 if K-hat = 1)
If Path 2 selects K-hat >= 3, further rows show consecutive pairs of clusters 1 vs 2, 2 vs 3, ..., (K-hat - 1) vs K-hat,
so that every cluster appears. Clusters are numbered by their majority known group (in the order of the known groups),
then by size (unlabelled data: by size). Legend: cluster k (n: counts of the known groups in the cluster).
Usage: python figures.py [names...]      -> figures/fig_<tag>.png
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from config import DATA, RESULTS, FIGS
from ssmdkmeans import core as M
from ssmdkmeans.style import apply, C, INK, INK2, GRID

apply(); plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
KS = np.arange(2, 9)
MK = ["o", "+", "^", "x", "D", "v", "P"]
L = "ABCDEFGHIJKLMN"

DS = {  # name: file, json, null, known groups (None = unlabelled), short names, PC mode, Path 1 K, figure title extras
    "Body dimensions": dict(file="bdims.csv", js="Body_dimensions", groups=["female", "male"], pcs="std"),
    "DNA methylation": dict(file="methylation.csv", js="DNA_methylation", known_panel=True, groups=["blood", "placenta", "other"], pcs="analysed", pair_cols=4),
    "Dermatology": dict(file="dermatology.csv", js="Dermatology", known_panel=True, pcs="analysed", total_var=34,
                        groups=["psoriasis", "seb. dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pit. rubra pilaris"],
                        short=["Pso", "SD", "LP", "PR", "CD", "PRP"],
                        pair_cols=2),  # abbreviations are given in the figure legend (caption)
    "HCV": dict(file="hcv.csv", js="HCV", known_panel=True, groups=["donor", "hepatitis", "fibrosis", "cirrhosis"], pcs="std", pair_cols=2),
    "Diabetes": dict(file="diabetes.csv", js="Diabetes", groups=None, pcs="std", path1=3, path1_pairs=True),
}


def scatter(ax, x, y, marker, color, small=14):
    if marker in ("+", "x"):
        ax.scatter(x, y, s=small * 2.0, marker=marker, color=color, alpha=0.9, lw=1.1)
    else:
        ax.scatter(x, y, s=small, marker=marker, color=color, alpha=0.75, lw=0.3, ec="white")


def lmark(marker, color, **kw):
    if marker in ("+", "x"):
        return Line2D([], [], marker=marker, ls="", color=color, ms=6.5, mew=1.3, **kw)
    return Line2D([], [], marker=marker, ls="", color=color, ms=5.5, **kw)


def project(Xw, labels, K, k, l):
    """Pair (k, l) on its maximized-SSMD direction (scaled so the gap between the means is the SSMD) and the first PC
    of the remaining variation."""
    p = Xw.shape[1]
    sizes, means, covs = M.cluster_stats(Xw, labels, K)
    R = M.reg_cov(covs, sizes, p); A = R[k] + R[l]; d = means[k] - means[l]
    a = np.linalg.solve(A, d); beta = float(np.sqrt(d @ a))
    m = (labels == k) | (labels == l)
    x = (Xw[m] - (means[k] + means[l]) / 2) @ a / np.sqrt(a @ A @ a)
    u = a / np.linalg.norm(a); Y = Xw[m] - np.outer(Xw[m] @ u, u); Y = Y - Y.mean(0)
    y = Y @ np.linalg.svd(Y, full_matrices=False)[2][0]
    return x, y, m, beta


def load(cfg):
    df = pd.read_csv(os.path.join(DATA, cfg["file"])); lab = df.pop("label").astype(str).to_numpy()
    return df.to_numpy(float), lab


def null_band(tag):
    f = os.path.join(RESULTS, f"null_{tag}.csv")
    if not os.path.exists(f):
        f = os.path.join(RESULTS, f"null_{tag}.partial.csv")
        if not os.path.exists(f):
            return None
    nd = pd.read_csv(f).filter(like="J_").replace(-np.inf, np.nan)[[f"J_{K}" for K in KS]]
    return nd.mean().to_numpy(), nd.std().to_numpy(), len(nd), float(np.nanpercentile(nd.max(1), 95))


def order_clusters(l, lab, groups):
    K = l.max() + 1
    sizes = np.bincount(l, minlength=K)
    if groups is None:
        key = [(-sizes[k],) for k in range(K)]
    else:
        maj = [groups.index(pd.Series(lab[l == k]).value_counts().index[0]) for k in range(K)]
        key = [(maj[k], -sizes[k]) for k in range(K)]
    order = sorted(range(K), key=lambda k: key[k])
    new = {old: i for i, old in enumerate(order)}
    return np.array([new[v] for v in l])


def cl_label(i, l, lab, cfg):
    n = int((l == i).sum())
    if cfg["groups"] is None:
        return f"cluster {i + 1} (n = {n})"
    names = cfg.get("short", cfg["groups"])
    vc = pd.Series(lab[l == i]).value_counts()
    parts = ", ".join(f"{c} {names[cfg['groups'].index(g)]}" for g, c in vc.items())
    return f"cluster {i + 1} ({n}: {parts})"


def pair_panel(ax, Xw, l, lab, cfg, i, j, title):
    K = l.max() + 1
    x, y, m, b = project(Xw, l, K, i, j)
    if np.mean(x[l[m] == i]) > 0:
        x = -x
    lm, gm = l[m], lab[m]
    groups = cfg["groups"]
    for kk in (i, j):
        if groups is None:
            s_ = lm == kk; scatter(ax, x[s_], y[s_], "o", C[kk % len(C)])
        else:
            for gi, g in enumerate(groups):
                s_ = (lm == kk) & (gm == g)
                if s_.any():
                    scatter(ax, x[s_], y[s_], MK[gi], C[kk % len(C)])
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_title(title.format(b=b), loc="left")
    h = [Line2D([], [], color=C[kk % len(C)], marker="o", ls="", ms=5, label=cl_label(kk, l, lab, cfg)) for kk in (i, j)]
    if groups is not None:
        names = cfg.get("short", groups)
        h += [lmark(MK[gi], INK2, label=f"known: {names[gi]}") for gi, g in enumerate(groups) if (gm == g).any()]
    ax.legend(handles=h, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1 if groups is None or len(h) <= 4 or max(len(x.get_label()) for x in h) > 52 else 2,
              frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_xlabel("Maximized-SSMD direction (SSMD units)", fontsize=8.5)
    ax.set_ylabel("Orthogonal to the maximized-SSMD direction", fontsize=8.5); ax.set_yticks([])
    return b



def jk_panel(ax, cfg, P, J, K0, kd, refined):
    nb = null_band(cfg["js"] + ("_refined" if refined else ""))
    if nb is not None:
        m0, s0, B, p95 = nb
        ax.fill_between(KS, m0 - 2 * s0, m0 + 2 * s0, color=GRID, lw=0); ax.plot(KS, m0, "--", color=INK2, lw=1)
    ax.axhline(3.0, color=C[1], lw=1.2, ls=(0, (5, 3)))
    if refined:
        J0 = np.array([P["byK"][str(K)]["J"] for K in KS])
        ax.plot(KS, J0, ":", color=C[0], lw=1.3, marker="o", ms=3, mfc="white", zorder=2)
        ax.text(2.12, J0[0] - 0.05, f"{J0[0]:.2f}", fontsize=7, color=C[0], va="top")
    ax.plot(KS, J, "-o", color=C[0], lw=2, ms=4.5, zorder=3)
    for K, v in zip(KS, J):
        ax.text(K + 0.1, v + 0.1, f"{v:.2f}", fontsize=7)
    txt = []
    if K0:
        ax.plot([K0], [J[K0 - 2]], "s", ms=11, mfc="none", mec=INK, mew=1.3, zorder=4); txt.append(f"Path 1: preset K = {K0}")
    if kd > 1:
        ax.plot([kd], [J[kd - 2]], "o", ms=12, mfc="none", mec=C[1], mew=1.6, zorder=4)
    txt.append(f"Path 2: K̂ = {kd}" + ("" if kd > 1 else " (no subgroups)"))
    ax.text(0.97, 0.96, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=8)
    lo = min(2.0, float(np.nanmin(m0 - 2 * s0)) if nb is not None else 2.0)
    ax.set_ylim(lo - 0.15, max(np.nanmax(J) + 0.8, 3.6)); ax.set_xticks(KS)
    ax.set_xlabel("Number of clusters K"); ax.set_ylabel("J(K)")
    ax.set_title("B. J(K) of SSMD k-means" + (" (with greedy refinement)" if refined else ""), loc="left")
    h = [Line2D([], [], color=C[0], marker="o", lw=2, ms=4.5, label="J(K), SSMD k-means"),
         Patch(color=GRID, label="No-cluster reference (mean ± 2 SD)"),
         Line2D([], [], color=C[1], ls=(0, (5, 3)), lw=1.2, label="Preset SSMD c = 3")]
    if refined:
        h.insert(1, Line2D([], [], color=C[0], ls=":", marker="o", ms=3, mfc="white", lw=1.3, label="J(K) without refinement"))
    ax.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    return nb


def known_matrix(X, lab, G):
    k = len(G); Mx = np.zeros((k, k))
    for i, g in enumerate(G):
        for j, h in enumerate(G):
            if i < j:
                A, B = X[lab == g], X[lab == h]; d = A.mean(0) - B.mean(0); S = np.cov(A.T) + np.cov(B.T)
                Mx[i, j] = Mx[j, i] = np.sqrt(d @ np.linalg.solve(S, d))
    return Mx


def matrix_panel(ax, X, lab, cfg, letter):
    from matplotlib.colors import LinearSegmentedColormap
    G = cfg["groups"]; names = cfg.get("short", G); k = len(G); Mx = known_matrix(X, lab, G)
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", C[0]])
    ax.imshow(np.where(np.eye(k, dtype=bool), np.nan, Mx), cmap=cmap, vmin=0, vmax=max(8.0, float(Mx.max()))); ax.grid(False)
    fs = 10 if k <= 3 else 8
    for i in range(k):
        for j in range(k):
            if i != j:
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=fs,
                        color=C[1] if Mx[i, j] < 3 else INK, fontweight="bold" if Mx[i, j] < 3 else "normal")
    ax.set_xticks(range(k)); ax.set_xticklabels(names, fontsize=8); ax.set_yticks(range(k)); ax.set_yticklabels(names, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(f"{letter}. Maximized SSMD between known groups\n(orange: below 3)", loc="left")
    return Mx


def make_fig3(name="Body dimensions"):
    """Figure 3 (body dimensions).  Top row: A first two PCs by sex, B J(K).  Middle row: C SSMD k-means, D GMM, E KM,
    F KM-std with K = 2, each pair of clusters on its maximized-SSMD direction.  Bottom row: G-J the same four
    partitions on the first two PCs (colour: cluster; marker: sex)."""
    from analysis import km, gmm
    from sklearn.metrics import adjusted_rand_score as ari
    cfg = DS[name]; X, lab = load(cfg); n, p = X.shape; P = json.load(open(os.path.join(RESULTS, f"paths_{cfg['js']}.json")))
    y = pd.factorize(lab)[0]; Xw = M.whiten(X); Xs = (X - X.mean(0)) / X.std(0)
    fig = plt.figure(figsize=(15.5, 15.5))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.05, 0.95], hspace=0.5)
    top = outer[0].subgridspec(1, 2, wspace=0.25); mid = outer[1].subgridspec(1, 4, wspace=0.22); bot = outer[2].subgridspec(1, 4, wspace=0.22)
    # A
    ax = fig.add_subplot(top[0, 0])
    Z = (X - X.mean(0)) / X.std(0, ddof=1); U, s_, Vt = np.linalg.svd(Z, full_matrices=False); T = U[:, :2] * s_[:2]; ve = 100 * s_ ** 2 / (s_ ** 2).sum()
    for gi, g in enumerate(cfg["groups"]):
        m = lab == g; scatter(ax, T[m, 0], T[m, 1], MK[gi], "black", small=12)   # black: colour is reserved for clusters in C-J
    ax.legend(handles=[lmark(MK[gi], "black", label=f"{g} ({(lab == g).sum()})") for gi, g in enumerate(cfg["groups"])],
              title="Known group", fontsize=7, title_fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.set_title(f"A. {name} (n = {n}, p = {p})\nmin SSMD of known groups = {P['separation_known']['min']:.2f}", loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"PC1 ({ve[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({ve[1]:.0f}%)")
    xl, yl = ax.get_xlim(), ax.get_ylim()
    # B
    ax = fig.add_subplot(top[0, 1]); J = np.array([P["byK"][str(K)]["J"] for K in KS]); jk_panel(ax, cfg, P, J, 2, 2, False)
    # C-F and G-J
    parts = [("SSMD k-means", np.array(P["byK"]["2"]["labels"])), ("GMM", gmm(X, 2)), ("KM", km(X, 2)), ("KM-std", km(Xs, 2))]
    for q, (meth, l0) in enumerate(parts):
        l = order_clusters(np.asarray(l0), lab, cfg["groups"])
        ax = fig.add_subplot(mid[0, q])
        pair_panel(ax, Xw, l, lab, cfg, 0, 1, f"{'CDEF'[q]}. {meth}, K = 2\n" + "SSMD = {b:.2f}" + f", ARI = {ari(y, l):.2f}")
        if q:
            ax.set_ylabel("")
        ax = fig.add_subplot(bot[0, q])
        for gi, g in enumerate(cfg["groups"]):
            for k in range(2):
                m = (lab == g) & (l == k)
                scatter(ax, T[m, 0], T[m, 1], MK[gi], C[k], small=10)
        ax.set_xlim(xl); ax.set_ylim(yl); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"PC1 ({ve[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({ve[1]:.0f}%)" if q == 0 else "")
        ax.set_title(f"{'GHIJ'[q]}. {meth}, K = 2\nARI = {ari(y, l):.2f}", loc="left")
    h = [Line2D([], [], marker="o", ls="", color=C[0], ms=6, label="cluster 1 (mostly female)"),
         Line2D([], [], marker="o", ls="", color=C[1], ms=6, label="cluster 2 (mostly male)"),
         lmark(MK[0], INK2, label="known: female"), lmark(MK[1], INK2, label="known: male")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.045))
    os.makedirs(FIGS, exist_ok=True); fig.savefig(os.path.join(FIGS, f"fig_{cfg['js']}.png"), dpi=300, bbox_inches="tight"); plt.close(fig); print("fig3 done")


def make(name):
    cfg = DS[name]; X, lab = load(cfg); n, p = X.shape
    P = json.load(open(os.path.join(RESULTS, f"paths_{cfg['js']}.json")))
    refined = cfg.get("refined", False)
    byK = P["byK_refined"] if refined else P["byK"]
    global KS
    KS = np.array(sorted(int(k) for k in byK))     # K = 2..8, or 2..10 for DNA methylation (K-hat = 8 at K_max = 8)
    J = np.array([byK[str(K)]["J"] for K in KS])
    ok = [K for K, v in zip(KS, J) if v >= 3]; kd = max(ok) if ok else 1
    labelled = cfg["groups"] is not None
    K0 = P.get("K_known") if labelled else cfg.get("path1")
    Kc = kd if kd >= 2 else K0                      # partition shown in panel C
    l = order_clusters(np.array(byK[str(Kc)]["labels"]), lab, cfg["groups"])
    Xw = M.whiten(X)
    p1pairs = cfg.get("path1_pairs", False) and kd < 2   # no Path 2 subgroups: show consecutive pairs of Path 1 instead of C
    npairs = (Kc - 1) if (kd >= 3 or p1pairs) else 0
    pc = 2 if p1pairs else cfg.get("pair_cols", 3)      # panels per row below the top row
    ntop = 2 if p1pairs else 3
    nrows = 1 + int(np.ceil(npairs / pc))
    fig = plt.figure(figsize=(12.6 if ntop == 3 else 10.4, 4.9 + 4.6 * (nrows - 1)))
    outer = fig.add_gridspec(nrows, 1, hspace=0.62 if nrows > 1 else 0.3)
    top = outer[0].subgridspec(1, ntop, wspace=0.28)
    rows = [outer[r].subgridspec(1, pc, wspace=0.18 if pc == 2 else 0.28) for r in range(1, nrows)]
    # ---- A: principal components
    ax = fig.add_subplot(top[0, 0])
    if cfg["pcs"] == "std":
        Z = (X - X.mean(0)) / X.std(0, ddof=1); U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        T = U[:, :2] * s[:2]; ve = 100 * s ** 2 / (s ** 2).sum(); xl, yl = f"PC1 ({ve[0]:.0f}%)", f"PC2 ({ve[1]:.0f}%)"
    else:
        T = X[:, :2]
        if "total_var" in cfg:
            v = X.var(0, ddof=1) / cfg["total_var"] * 100; xl, yl = f"PC1 ({v[0]:.0f}%)", f"PC2 ({v[1]:.0f}%)"
        else:
            xl, yl = "PC1", "PC2"
    if labelled:
        for gi, g in enumerate(cfg["groups"]):
            m = lab == g; scatter(ax, T[m, 0], T[m, 1], MK[gi], C[gi], small=12)
        ax.legend(handles=[lmark(MK[gi], C[gi], label=f"{g} ({(lab == g).sum()})") for gi, g in enumerate(cfg["groups"])],
                  title="Known group", fontsize=7, title_fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=2, frameon=False)
        sub = f"min SSMD of known groups = {P['separation_known']['min']:.2f}"
    elif kd >= 2:
        for k in range(kd):
            m = l == k; scatter(ax, T[m, 0], T[m, 1], "o", C[k], small=12)
        ax.legend(handles=[lmark("o", C[k], label=f"Path 2 cluster {k + 1} ({(l == k).sum()})") for k in range(kd)],
                  fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        sub = "no known groups"
    else:
        scatter(ax, T[:, 0], T[:, 1], "o", INK2, small=10); sub = "no known groups"
    ax.set_title(f"A. {name} (n = {n}, p = {p})\n{sub}", loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(xl); ax.set_ylabel(yl)
    # ---- B: J(K)
    ax = fig.add_subplot(top[0, 1]); nb = jk_panel(ax, cfg, P, J, K0, kd, refined)
    # ---- C: closest pair, or the known-group SSMD matrix (omitted when Path 1 pairs are shown)
    sizes, means, covs = M.cluster_stats(Xw, l, Kc); Mx, beta = M.pairwise_maxssmd(means, M.reg_cov(covs, sizes, p))
    iu = np.triu_indices(Kc, 1); q = int(np.argmin(beta)); i, j = iu[0][q], iu[1][q]
    if not p1pairs:
        ax = fig.add_subplot(top[0, 2])
        if kd == 2 and labelled and K0 == 2:
            t = "C. Paths 1 and 2 (K = 2): clusters 1 vs 2\nSSMD = {b:.2f}"
        elif kd == 2:
            t = "C. Path 2 (K̂ = 2): clusters 1 vs 2\nSSMD = {b:.2f}"
        elif kd >= 3:
            t = f"C. Path 2 (K̂ = {kd}): closest pair, clusters {i + 1} vs {j + 1}\n" + "SSMD = {b:.2f}"
        else:
            t = f"C. Path 1 (preset K = {Kc}): closest pair, clusters {i + 1} vs {j + 1}\n" + "SSMD = {b:.2f}"
        if cfg.get("known_panel"):
            matrix_panel(ax, X, lab, cfg, "C")
        else:
            pair_panel(ax, Xw, l, lab, cfg, i, j, t)
    # ---- consecutive pairs
    first = 2 if p1pairs else 3
    tag = f"Path 1 (preset K = {Kc})" if p1pairs else f"Path 2 (K̂ = {kd})"
    for q in range(npairs):
        ax = fig.add_subplot(rows[q // pc][0, q % pc])
        pair_panel(ax, Xw, l, lab, cfg, q, q + 1, f"{L[first + q]}. {tag}: clusters {q + 1} vs {q + 2}\n" + "SSMD = {b:.2f}")
    os.makedirs(FIGS, exist_ok=True); out = os.path.join(FIGS, f"fig_{cfg['js']}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    info = dict(name=name, K_hat=kd, J=[round(v, 3) for v in J], null=None if nb is None else dict(B=nb[2], p95=round(nb[3], 3)),
                pairs=np.round(Mx[np.triu_indices(Kc, 1)], 2).tolist(), sizes=np.bincount(l).tolist())
    print(info)
    return info


if __name__ == "__main__":
    names = sys.argv[1:] or list(DS)
    res = [make_fig3() if nm == "Body dimensions" else make(nm) for nm in names]
    json.dump(res, open(os.path.join(RESULTS, "figures_info.json"), "w"), indent=1, default=lambda o: o.item())
