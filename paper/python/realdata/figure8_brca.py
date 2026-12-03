"""Figure 8 (TCGA-BRCA): A PCs coloured by the Path 2 subgroups, B J(K) of SSMD k-means and the
no-cluster reference, C the two subgroups on their maximized-SSMD direction,
D expression of marker genes (not used in forming the subgroups); cluster 2 tumours marked by expression profile."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from config import DATA, RESULTS, FIGS
from ssmdkmeans import core as M
from figures import DS, KS, scatter, lmark, jk_panel, pair_panel, order_clusters, null_band
from ssmdkmeans.style import C, INK, INK2

DS["Breast cancer"] = dict(file="brca.csv", js="BRCA", groups=None, pcs="analysed", refined=False)  # J(K) is computed with the greedy refinement for every data set
TOTAL_VAR = 5831.19          # total variance of the 2,000 analysed genes (log2 TPM + 1)
cfg = DS["Breast cancer"]
df = pd.read_csv(os.path.join(DATA, "brca.csv")); lab = df.pop("label").astype(str).to_numpy(); X = df.to_numpy(float); n, p = X.shape
P = json.load(open(os.path.join(RESULTS, "paths_BRCA.json"))); byK = P["byK"]
J = np.array([byK[str(K)]["J"] for K in KS]); ok = [K for K, v in zip(KS, J) if v >= 3]; kd = max(ok) if ok else 1
l = order_clusters(np.array(byK[str(kd)]["labels"]), lab, None); Xw = M.whiten(X)
fig = plt.figure(figsize=(12.6, 9.9)); outer = fig.add_gridspec(2, 1, hspace=0.62, height_ratios=[1, 0.9])
top = outer[0].subgridspec(1, 3, wspace=0.28); bot = outer[1].subgridspec(1, 1)
ax = fig.add_subplot(top[0, 0]); v = 100 * X.var(0, ddof=1) / TOTAL_VAR
for k in range(kd):
    m = l == k; scatter(ax, X[m, 0], X[m, 1], "o", C[k], small=12)
ax.legend(handles=[lmark("o", C[k], label=f"Path 2 cluster {k + 1} ({(l == k).sum()})") for k in range(kd)],
          fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
ax.set_title(f"A. Breast cancer (n = {n}, p = {p})\nno known groups", loc="left")
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"PC1 ({v[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({v[1]:.0f}%)")
ax = fig.add_subplot(top[0, 1]); nb = jk_panel(ax, cfg, P, J, None, kd, False)
ax = fig.add_subplot(top[0, 2]); b = pair_panel(ax, Xw, l, lab, cfg, 0, 1, "C. Path 2 (K̂ = 2): clusters 1 vs 2\nSSMD = {b:.2f}")
# D: marker genes, examined after the subgroups were formed
mk = pd.read_csv(os.path.join(DATA, "brca_markers.csv"), index_col=0); genes = ["ESR1", "PGR", "FOXA1", "ERBB2", "KRT5", "FOXC1"]
ax = fig.add_subplot(bot[0, 0]); w = 0.34
for k in range(kd):
    data = [mk[g].to_numpy()[l == k] for g in genes]; pos = np.arange(len(genes)) + (k - 0.5) * w * 1.15
    bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
    for bx in bp["boxes"]: bx.set_facecolor(C[k]); bx.set_alpha(0.8); bx.set_edgecolor("white")
    for gi, d in enumerate(data):
        ax.scatter(np.random.default_rng(gi + 10 * k).normal(pos[gi], 0.045, len(d)), d, s=3, c=INK2, alpha=0.25, lw=0)
ax.set_xticks(range(len(genes)), genes); ax.axvline(3.5, color=INK2, lw=0.8, ls=":"); ax.set_ylabel("Expression, log₂(TPM + 1)")
ax.legend(handles=[Line2D([], [], color=C[k], marker="s", ls="", ms=7, label=f"cluster {k + 1} (n = {(l == k).sum()})") for k in range(kd)],
          fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=2)
ax.set_title("D. Marker genes, examined after the subgroups were formed: luminal (ESR1, PGR, FOXA1), HER2 (ERBB2) and basal (KRT5, FOXC1)", loc="left")
os.makedirs(FIGS, exist_ok=True); fig.savefig(os.path.join(FIGS, "fig_BRCA.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
print(dict(K_hat=kd, J=np.round(J, 3).tolist(), null=None if nb is None else dict(B=nb[2], p95=round(nb[3], 3)), SSMD_C=round(b, 3), sizes=np.bincount(l).tolist()))
