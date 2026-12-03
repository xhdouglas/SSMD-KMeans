"""Sensitivity of the breast cancer subgroup to the number of genes and of principal components (Sections 4.6 and S7.2):
J(2) and J(3) of SSMD k-means (120 starts, greedy refinement) with 1,000 or 5,000 genes (five PCs) and with three or
eight PCs (2,000 genes), and the overlap of the smaller cluster with the 186-tumour subgroup of the main analysis.

Usage:  python brca_sensitivity.py       -> results/brca_sensitivity.csv
"""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from config import DATA, RESULTS, N_INIT
from ssmdkmeans import core as M

ref = np.array(json.load(open(os.path.join(RESULTS, "paths_BRCA.json")))["byK"]["2"]["labels"]); ref = ref == np.argmin(np.bincount(ref))
rows = []
for f, genes, pcs in [("brca_g1000_pc5.csv", 1000, 5), ("brca_g5000_pc5.csv", 5000, 5), ("brca_g2000_pc3.csv", 2000, 3), ("brca_g2000_pc8.csv", 2000, 8)]:
    X = pd.read_csv(os.path.join(DATA, f)).drop(columns="label").to_numpy(float); Xw = M.whiten(X)
    l, J2 = M.maxssmd_kmeans(Xw, 2, seed=1, n_init=N_INIT, Xs=M.start_frames(Xw, 2), refine=True); l = np.asarray(l)
    g = l == np.argmin(np.bincount(l))
    J3 = M.maxssmd_kmeans(Xw, 3, seed=1, n_init=N_INIT, Xs=M.start_frames(Xw, 3), refine=True)[1]
    rows.append(dict(genes=genes, PCs=pcs, J2=round(J2, 2), J3=round(J3, 2), smaller_cluster=int(g.sum()), overlap_with_186=int((g & ref).sum())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "brca_sensitivity.csv"), index=False)
