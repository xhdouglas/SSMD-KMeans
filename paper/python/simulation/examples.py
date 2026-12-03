"""Illustrative examples: Figure 1 of the manuscript and Supplementary Figure S1.

Figure 1   three parallel elongated groups (within-group correlation 0.95, 100 observations each, p = 2), neighbouring
           groups separated by a population SSMD of 3 * sqrt(2) = 4.24 (Qiu-Joe "separated" level), clustered by SSMD
           k-means, standard k-means and the Gaussian mixture with K = 2, 3, 4; criteria J(K), scree plot, BIC.
Figure S1  three groups of 100 spherical (A, B) or correlated (C, rho = 0.9) observations: (A) equally spaced 5 within-
           group SD apart; (B, C) groups 1 and 2 5 SD apart and group 3 11 SD beyond group 2 (along the separating
           direction); C is a linear transformation of the sample of B, so, by affine invariance, it gives the same J(K).
The no-cluster reference band (n = 300, p = 2) is read from results/nullref.jsonl (python run_sim.py nullref).

Usage:  python examples.py          -> figures/fig1_illustration.png, figures/figS1_examples.png, results/examples.json
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import adjusted_rand_score as ari
from ssmdkmeans import core as M, rules as R
from ssmdkmeans.style import apply, C, INK, INK2, GRID

RES = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
MK = ["o", "^", "s"]
KS = list(range(2, 9))
N_INIT = 3


# ----------------------------------------------------------------------------- data
def fig1_data(seed=1):
    rng = np.random.default_rng(seed)
    S = np.array([[1, 0.95], [0.95, 1]]); L = np.linalg.cholesky(S)
    step = 3 * np.sqrt(2) * np.sqrt(2 * 0.05) / np.sqrt(2) * np.array([1, -1])   # pop. SSMD 4.24 between neighbours
    mu = [-step, np.zeros(2), step]
    X = np.vstack([m + rng.standard_normal((100, 2)) @ L.T for m in mu]); y = np.repeat([0, 1, 2], 100)
    return X, y


def figS1_data(which, seed=2):
    rng = np.random.default_rng([seed, 0 if which == "A" else 1])    # B and C share one sample
    if which == "A":
        mu = [np.array([0., 0]), np.array([5., 0]), np.array([10., 0])]; S = np.eye(2)
        X = np.vstack([m + rng.standard_normal((100, 2)) for m in mu])
    else:
        mu = [np.array([0., 0]), np.array([5., 0]), np.array([16., 0])]
        Z = np.vstack([m + rng.standard_normal((100, 2)) for m in mu])
        if which == "B":
            X = Z
        else:   # same arrangement, correlated variables (rho = 0.9): an affine image of B's design
            S = np.array([[1, 0.9], [0.9, 1]]); w, V = np.linalg.eigh(S)
            minor = V[:, 0] * np.sqrt(w[0]); major = V[:, 1] * np.sqrt(w[1])
            X = Z @ np.vstack([minor, major])      # a linear image of the sample of B
    return X, np.repeat([0, 1, 2], 100)


# ----------------------------------------------------------------------------- methods
def pair_matrix(X, l):
    u, lab = np.unique(l, return_inverse=True); K = len(u); p = X.shape[1]
    sizes, means, covs = M.cluster_stats(X, lab, K)
    Mx = np.full((K, K), np.nan)
    if sizes.min() >= p + 1:
        Mx = M.pairwise_maxssmd(means, M.reg_cov(covs, sizes, p))[0]
    else:
        ok = sizes >= p + 1; R_ = M.reg_cov(np.where(ok[:, None, None], covs, np.eye(p)[None]), np.maximum(sizes, p + 1), p)
        for i in range(K):
            for j in range(i + 1, K):
                if ok[i] and ok[j]:
                    d = means[i] - means[j]; Mx[i, j] = Mx[j, i] = np.sqrt(d @ np.linalg.solve(R_[i] + R_[j], d))
    return Mx, sizes


def ssmd_fits(X, seed=1):
    Xw = M.whiten(X); out = {}
    for K in KS:
        l, J = M.maxssmd_kmeans(Xw, K, seed=seed, n_init=N_INIT, Xs=M.start_frames(Xw, K), refine=True); out[K] = (np.asarray(l), J)
    return out


def null_band(n=300, p=2):
    f = os.path.join(RES, "nullref.jsonl")
    if not os.path.exists(f):
        return None
    J = np.array([[r["J"][str(K)] for K in KS] for r in map(json.loads, open(f)) if r["n"] == n and r["p"] == p], float)
    return (J.mean(0), J.std(0)) if len(J) else None


def relabel(l, y):
    """Number the clusters by the true group they overlap most (then by size), as in the figures."""
    K = l.max() + 1
    key = sorted(range(K), key=lambda k: (np.bincount(y[l == k], minlength=3).argmax(), -np.sum(l == k)))
    m = {k: i for i, k in enumerate(key)}; return np.array([m[v] for v in l])


# ----------------------------------------------------------------------------- drawing
def part_panel(ax, X, y, l, title):
    for k in range(l.max() + 1):
        for g in range(3):
            m = (l == k) & (y == g)
            ax.scatter(X[m, 0], X[m, 1], s=9, marker=MK[g], color=C[k % len(C)], lw=0.3, ec="white")
        c = np.median(X[l == k], 0)
        ax.text(c[0], c[1], f"C{k + 1}", fontsize=8, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C[k % len(C)], lw=1.2))
    ax.set_title(title, loc="left", fontsize=9.5); ax.set_xlabel("Variable 1")


def ssmd_text(ax, X, l):
    """Pairwise SSMD values of a partition, written in the (blank) axes ax below its scatter plot."""
    Mx, sizes = pair_matrix(X, l); K = len(sizes)
    vals = {(i, j): Mx[i, j] for i in range(K) for j in range(i + 1, K)}
    finite = [v for v in vals.values() if np.isfinite(v)]
    J = min(finite) if len(finite) == len(vals) else None
    head = f"J({K}) = min = {J:.2f}" if J is not None else f"J({K}) undefined"
    ax.axis("off")
    ax.text(0.0, 0.95, head, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
    items = list(vals.items()); col = 2 if len(items) > 3 else 1
    for t, ((i, j), v) in enumerate(items):
        r, c = t % 3 if col == 2 else t, t // 3 if col == 2 else 0
        s = f"C{i + 1}–C{j + 1}: " + (f"{v:.2f}" if np.isfinite(v) else "–")
        bold = J is not None and np.isfinite(v) and abs(v - J) < 1e-9
        ax.text(0.02 + 0.52 * c, 0.77 - 0.17 * r, s, transform=ax.transAxes, fontsize=8.5, va="top",
                fontweight="bold" if bold else "normal", color=INK if bold else INK2)
    if J is None:
        small = [f"C{k + 1}" for k in range(K) if sizes[k] < X.shape[1] + 1]
        ax.text(0.02, 0.77 - 0.17 * 3, f"– undefined: {', '.join(small)} has only {min(sizes)} obs.", transform=ax.transAxes, fontsize=7.5, style="italic", va="top", color=INK2)
    return J, {f"C{i + 1}-C{j + 1}": (float(v) if np.isfinite(v) else None) for (i, j), v in vals.items()}


def jk_panel(ax, J, title, band):
    if band is not None:
        m0, s0 = band; ax.fill_between(KS, m0 - 2 * s0, m0 + 2 * s0, color=GRID, lw=0); ax.plot(KS, m0, "--", color=INK2, lw=1)
        ax.text(2, 1.5, "no-cluster reference (mean ± 2 SD)", fontsize=7.5, color=INK2, va="bottom")
    ax.axhline(3, color=C[1], ls=(0, (5, 3)), lw=1.4); ax.text(8, 3.03, "threshold c = 3", color=C[1], ha="right", va="bottom", fontsize=8)
    Jv = [J[K] for K in KS]; ax.plot(KS, Jv, "-o", color=C[0], lw=2, ms=5)
    ok = [K for K in KS if J[K] >= 3]; kh = max(ok) if ok else 1
    if kh > 1:
        ax.scatter([kh], [J[kh]], s=150, facecolor="none", edgecolor=C[1], lw=1.8, zorder=5)
        ax.annotate(f"K̂ = max{{K: J(K) ≥ 3}} = {kh}", (kh, J[kh]), (8, max(Jv) + 0.25), color=C[1], fontsize=8, ha="right",
                    arrowprops=dict(arrowstyle="-", color=C[1], lw=0.8))
    for K in (2, 3, 4):
        ax.annotate(f"{J[K]:.2f}", (K, J[K]), (4, 5), textcoords="offset points", fontsize=8)
    ax.set_ylim(1.4, max(Jv) + 0.6); ax.set_xticks(KS); ax.set_xlabel("Number of clusters K"); ax.set_ylabel("J(K)")
    ax.set_title(title, loc="left", fontsize=9.5)
    return kh


def row_titles(fig, gs, titles):
    for r, t in enumerate(titles):
        y = gs[2 * r, 0].get_position(fig).y1
        fig.text(0.02, y + 0.022, t, fontsize=12.5, fontweight="bold")


def legend_top(fig):
    h = [Line2D([], [], marker=MK[g], ls="", color=INK2, ms=6, label=f"True group {g + 1}") for g in range(3)]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9,
               title="Marker shape = true group;  colour and label = estimated cluster", title_fontsize=9)


def figure1(seed=1):
    X, y = fig1_data(seed); band = null_band()
    apply(); fig = plt.figure(figsize=(15.8, 19)); gs = fig.add_gridspec(6, 4, height_ratios=[1, 0.36] * 3, hspace=0.42, wspace=0.32, top=0.93, bottom=0.03)
    info = {}
    # A: SSMD k-means
    fits = ssmd_fits(X); J = {K: fits[K][1] for K in KS}; rowA = {}
    for c, K in enumerate((2, 3, 4)):
        ax = fig.add_subplot(gs[0, c]); l = relabel(fits[K][0], y)
        part_panel(ax, X, y, l, f"A{c + 1}. K = {K}  (ARI = {ari(y, l):.2f})"); j, pairs = ssmd_text(fig.add_subplot(gs[1, c]), X, l)
        if c == 0: ax.set_ylabel("Variable 2")
        rowA[K] = dict(ARI=float(ari(y, l)), J=j, pairs=pairs, sizes=np.bincount(l).tolist(),
                       table=[np.bincount(y[l == k], minlength=3).tolist() for k in range(K)])
    ax = fig.add_subplot(gs[0, 3]); kh = jk_panel(ax, J, "A4. SSMD criterion J(K)", band)
    info["SSMD k-means"] = dict(partitions=rowA, J={K: float(v) for K, v in J.items()}, K_hat=kh)
    # B: k-means
    fk = {K: R.km(X, K, n_init=10, seed=1) for K in range(1, 9)}; rowB = {}
    for c, K in enumerate((2, 3, 4)):
        ax = fig.add_subplot(gs[2, c]); l = relabel(fk[K].labels_, y)
        part_panel(ax, X, y, l, f"B{c + 1}. K = {K}  (ARI = {ari(y, l):.2f})"); j, pairs = ssmd_text(fig.add_subplot(gs[3, c]), X, l)
        if c == 0: ax.set_ylabel("Variable 2")
        rowB[K] = dict(ARI=float(ari(y, l)), J=j, pairs=pairs)
    W = [fk[K].inertia_ for K in range(1, 9)]; ke = R.kneedle(list(range(1, 9)), W)
    ax = fig.add_subplot(gs[2, 3]); ax.plot(range(1, 9), W, "-o", color=INK2, lw=2, ms=5)
    ax.scatter([ke], [W[ke - 1]], s=150, facecolor="none", edgecolor=C[1], lw=1.8, zorder=5)
    ax.annotate(f"elbow (Kneedle)\nK = {ke}", (ke, W[ke - 1]), (5.5, max(W) * 0.6), color=C[1], fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=C[1], lw=0.8))
    ax.set_xticks(range(1, 9)); ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Within-cluster sum of squares (WCSS)")
    ax.set_title("B4. Scree plot of k-means WCSS", loc="left", fontsize=9.5)
    info["k-means"] = dict(partitions=rowB, elbow=ke)
    # C: Gaussian mixture
    fg = {K: R.gmm(X, K, n_init=2, seed=1) for K in range(1, 9)}; rowC = {}
    for c, K in enumerate((2, 3, 4)):
        ax = fig.add_subplot(gs[4, c]); l = relabel(fg[K].predict(X), y)
        part_panel(ax, X, y, l, f"C{c + 1}. K = {K}  (ARI = {ari(y, l):.2f})"); j, pairs = ssmd_text(fig.add_subplot(gs[5, c]), X, l)
        if c == 0: ax.set_ylabel("Variable 2")
        rowC[K] = dict(ARI=float(ari(y, l)), J=j, pairs=pairs, sizes=np.bincount(l, minlength=K).tolist())
    B = [fg[K].bic(X) for K in range(1, 9)]; kb = int(np.argmin(B)) + 1
    ax = fig.add_subplot(gs[4, 3]); ax.plot(range(1, 9), B, "-o", color=INK2, lw=2, ms=5)
    ax.scatter([kb], [B[kb - 1]], s=150, facecolor="none", edgecolor=C[1], lw=1.8, zorder=5)
    ax.annotate(f"BIC minimum\nK = {kb}", (kb, B[kb - 1]), (5.5, (max(B) + min(B)) / 2), color=C[1], fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=C[1], lw=0.8))
    ax.text(0.95, 0.95, "smaller is better", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    ax.set_xticks(range(1, 9)); ax.set_xlabel("Number of clusters K"); ax.set_ylabel("BIC")
    ax.set_title("C4. GMM criterion: BIC", loc="left", fontsize=9.5)
    info["Gaussian mixture"] = dict(partitions=rowC, BIC_K=kb)
    row_titles(fig, gs, ("A. SSMD k-means", "B. Standard k-means", "C. Gaussian mixture model (GMM)"))
    legend_top(fig); fig.savefig(os.path.join(FIG, "fig1_illustration.png"), dpi=200); plt.close(fig)
    return info


def figureS1(seed=2):
    band = null_band(); apply()
    fig = plt.figure(figsize=(15.8, 19)); gs = fig.add_gridspec(6, 4, height_ratios=[1, 0.36] * 3, hspace=0.42, wspace=0.32, top=0.93, bottom=0.03)
    titles = {"A": "A. Three equally spaced groups, uncorrelated variables", "B": "B. Groups 1 and 2 close and group 3 far, uncorrelated variables",
              "C": "C. The arrangement of B with correlated variables (ρ = 0.9)"}
    info = {}
    for r, w in enumerate("ABC"):
        X, y = figS1_data(w, seed); fits = ssmd_fits(X); J = {K: fits[K][1] for K in KS}; parts = {}
        for c, K in enumerate((2, 3, 4)):
            ax = fig.add_subplot(gs[2 * r, c]); l = relabel(fits[K][0], y)
            part_panel(ax, X, y, l, f"{w}{c + 1}. K = {K}  (ARI = {ari(y, l):.2f})"); j, pairs = ssmd_text(fig.add_subplot(gs[2 * r + 1, c]), X, l)
            parts[K] = dict(ARI=float(ari(y, l)), J=j, pairs=pairs)
            if c == 0:
                ax.set_ylabel("Variable 2")
        ax = fig.add_subplot(gs[2 * r, 3]); kh = jk_panel(ax, J, f"{w}4. SSMD criterion J(K)", band)
        info[w] = dict(partitions=parts, J={K: float(v) for K, v in J.items()}, K_hat=kh)
    row_titles(fig, gs, [titles[w] for w in "ABC"])
    legend_top(fig); fig.savefig(os.path.join(FIG, "figS1_examples.png"), dpi=200); plt.close(fig)
    return info


if __name__ == "__main__":
    res = dict(figure1=figure1(), figureS1=figureS1())
    json.dump(res, open(os.path.join(RES, "examples.json"), "w"), indent=1, default=float)
    f1 = res["figure1"]
    print("Figure 1: SSMD k-means J =", {K: round(v, 2) for K, v in f1["SSMD k-means"]["J"].items()}, "K-hat", f1["SSMD k-means"]["K_hat"])
    print("  ARI SSMD", {K: round(v["ARI"], 2) for K, v in f1["SSMD k-means"]["partitions"].items()},
          "KM", {K: round(v["ARI"], 2) for K, v in f1["k-means"]["partitions"].items()}, "elbow", f1["k-means"]["elbow"],
          "GMM", {K: round(v["ARI"], 2) for K, v in f1["Gaussian mixture"]["partitions"].items()}, "BIC K", f1["Gaussian mixture"]["BIC_K"])
    for w, v in res["figureS1"].items():
        print("Figure S1", w, {K: round(x, 2) for K, x in v["J"].items()}, "K-hat", v["K_hat"])
