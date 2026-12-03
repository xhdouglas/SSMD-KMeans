"""Supplementary Figure S3.
Outcomes of the subgroups in the data without known groups (diabetes: progression; breast cancer: survival)."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score as ari
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from config import DATA, RESULTS, FIGS
from ssmdkmeans.style import apply, C, INK, INK2, GRID
from ssmdkmeans import core as M
from analysis import km, gmm, min_ssmd
from figures import scatter, lmark, order_clusters

apply(); plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})


def fig_S3():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7)); axes = axes.ravel()
    # A: diabetes progression by Path 1 subgroups (K = 3, numbered by size as in Figure 8)
    P = json.load(open(os.path.join(RESULTS, "paths_Diabetes.json"))); y = pd.read_csv(os.path.join(DATA, "diabetes_outcome.csv")).target.to_numpy()
    lab = np.array(["none"] * len(y)); l = order_clusters(np.array(P["byK"]["3"]["labels"]), lab, None)
    ax = axes[0]; data = [y[l == k] for k in range(3)]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color=INK), showfliers=False)
    for k, b in enumerate(bp["boxes"]): b.set_facecolor(C[k]); b.set_alpha(0.8); b.set_edgecolor("white")
    for k, d in enumerate(data): ax.scatter(np.random.default_rng(k).normal(k + 1, 0.06, len(d)), d, s=5, c=INK2, alpha=0.35, lw=0)
    ax.set_xticks([1, 2, 3], [f"cluster {k + 1}\n(n = {(l == k).sum()})" for k in range(3)])
    ax.set_ylabel("Disease progression at one year"); ax.set_ylim(0, 420)
    ax.set_title("A. Diabetes: progression by Path 1 subgroup (K = 3)", loc="left")
    ax.text(0.02, 0.98, "Subgroups: R² = 0.26 (min pairwise SSMD 2.38)\nSame 7 variables as continuous predictors: R² = 0.50",
            transform=ax.transAxes, fontsize=7.5, va="top")
    kmf = KaplanMeierFitter()
    # B: breast cancer (TCGA-BRCA) overall survival; the silhouette rule gave nearly the same two clusters (ARI 0.95)
    P = json.load(open(os.path.join(RESULTS, "paths_BRCA.json"))); o = pd.read_csv(os.path.join(DATA, "brca_outcome.csv"))
    okb = (o["OS.time"].notna() & (o["OS.time"] > 0)).to_numpy(); T = o["OS.time"].to_numpy()[okb] / 365.25; E = o["OS"].to_numpy()[okb].astype(int)
    l = order_clusters(np.array(P["byK"]["2"]["labels"]), np.array(["none"] * len(o)), None)[okb]
    ax = axes[1]
    for k, lb in [(0, "SSMD k-means cluster 1"), (1, "SSMD k-means cluster 2 (basal-like expression)")]:
        kmf.fit(T[l == k], E[l == k]); ax.step(kmf.timeline, kmf.survival_function_.iloc[:, 0], where="post", color=C[k], lw=2, label=f"{lb} (n = {(l == k).sum()})")
    ax.axvline(3, color=INK2, lw=0.8, ls=":")
    p5 = logrank_test(T[l == 1], T[l == 0], E[l == 1], E[l == 0]).p_value
    ax.text(0.98, 0.98, f"Whole follow-up: log-rank p = {p5:.2f} (hazards cross)\nFirst 3 years, adjusted for age and stage:\nHR 2.48 (95% CI 1.43–4.31), p = 0.001",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="top")
    ax.set_xlim(0, 15); ax.set_ylim(0, 1.02); ax.set_xlabel("Years"); ax.set_ylabel("Overall survival"); ax.legend(fontsize=6.8, loc="lower left", frameon=False)
    ax.set_title("B. Breast cancer: overall survival by subgroup", loc="left")
    print("BRCA p logrank", p5)
    fig.tight_layout(); os.makedirs(FIGS, exist_ok=True); fig.savefig(os.path.join(FIGS, "figS3_outcomes.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    import sys
    fig_S3()                # Supplementary Figure S3 (outcomes of the subgroups)
    print("done")
