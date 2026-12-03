"""Section 4: Paths 1 and 2 of SSMD k-means and the comparison methods on the six data sets (Tables 3-5).

For every data set:
  * SSMD k-means with the greedy refinement, K = 2..K_max (K_max = 8; 10 for the DNA methylation data), 120 starts,
    with three sets of starts (seeds 1, 2, 3; seed 1 is reported);
  * Path 2: K-hat = max{K : J(K) >= 3};
  * comparison rules over K = 1..K_max: elbow (Kneedle), silhouette, Calinski-Harabasz and gap on k-means of the
    standardized variables, BIC on the Gaussian mixture;
  * data sets with known groups: Table 3 (separation of the known groups, 10-fold cross-validated version), Path 1 at
    the number of known groups (k-means on raw and standardized data, Gaussian mixture, SSMD k-means; Table 4),
    and homogeneity and ARI of every Path 2 partition (Table 5).

Usage:  python analysis.py [names...]        -> results/paths_<tag>.json, results/table3.csv, table4.csv, table5.csv
        python analysis.py --tables          (only rewrite the tables from the stored JSON files)
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score as ari, homogeneity_score as homog
from config import SETS, N_INIT, SEEDS, C_THRESHOLD, RESULTS, load, results_path
from ssmdkmeans import core as M, rules as CR


def min_ssmd(X, labels):
    """Minimum pairwise maximized SSMD of a partition (shrinkage toward S_W, as for J); nan if a cluster has fewer
    than p + 1 observations; None for a single cluster."""
    u, lab = np.unique(labels, return_inverse=True)
    K, p = len(u), X.shape[1]
    if K < 2:
        return None
    sizes, means, covs = M.cluster_stats(X, lab, K)
    if np.min(sizes) < p + 1:
        return float("nan")
    return float(M.pairwise_maxssmd(means, M.reg_cov(covs, sizes, p))[1].min())


def separation_known(X, y, folds=10, seed=1):
    """Table 3: maximized SSMD between every pair of known groups (unshrunk covariances), the minimum over pairs,
    AUC = Phi(min), and the 10-fold cross-validated SSMD (direction estimated on the training folds)."""
    groups = list(dict.fromkeys(y))
    best, mat = (np.inf, None), {}
    for i, g in enumerate(groups):
        for h in groups[i + 1:]:
            A, B = X[y == g], X[y == h]
            d = A.mean(0) - B.mean(0); S = np.cov(A.T) + np.cov(B.T)
            b = float(np.sqrt(d @ np.linalg.solve(S, d))); mat[f"{g} | {h}"] = b
            if b < best[0]:
                best = (b, (g, h))

    def cv_pair(g, h):
        rng = np.random.default_rng(seed); idx = np.where((y == g) | (y == h))[0]; rng.shuffle(idx)
        score = np.empty(len(idx)); fold = np.arange(len(idx)) % folds
        for f in range(folds):
            tr, te = idx[fold != f], idx[fold == f]
            A, B = X[tr][y[tr] == g], X[tr][y[tr] == h]
            S = np.cov(A.T) + np.cov(B.T); a = np.linalg.solve(S, A.mean(0) - B.mean(0))
            a = a / np.sqrt(a @ S @ a)
            score[fold == f] = (X[te] - (A.mean(0) + B.mean(0)) / 2) @ a
        yy = y[idx]; sa, sb = score[yy == g], score[yy == h]
        return float((sa.mean() - sb.mean()) / np.sqrt(sa.var(ddof=1) + sb.var(ddof=1)))

    cv = min(cv_pair(g, h) for i, g in enumerate(groups) for h in groups[i + 1:])
    return dict(min=best[0], pair=best[1], AUC=float(norm.cdf(best[0])), CV=cv, pairs=mat)


def km(X, K):
    return CR.km(X, K, n_init=10, seed=1).labels_


def gmm(X, K):
    return CR.gmm(X, K, n_init=5, seed=1).predict(X)


def analyse(name, log=print):
    cfg = SETS[name]
    X, lab = load(name); n, p = X.shape; KS = list(range(2, cfg["kmax"] + 1))
    known = cfg["groups"] is not None
    y = np.array([cfg["groups"].index(v) for v in lab]) if known else None
    Xw = M.whiten(X)
    out = dict(name=name, n=n, p=p, Kmax=cfg["kmax"], refine=True, byK={})
    if known:
        out.update(K_known=len(cfg["groups"]), labels_known=lab.tolist())
    # ---- SSMD k-means, K = 2..K_max, three sets of starts
    for s in SEEDS:
        Js = []
        for K in KS:
            l, J = M.maxssmd_kmeans(Xw, K, seed=s, n_init=N_INIT, Xs=M.start_frames(Xw, K), refine=True)
            Js.append(float(J))
            if s == 1:
                l = np.asarray(l); e = dict(labels=l.tolist(), J=float(J), sizes=np.bincount(l, minlength=K).tolist())
                if known:
                    e.update(ARI=float(ari(lab, l)), homogeneity=float(homog(lab, l)))
                out["byK"][str(K)] = e
        if s != 1:
            out[f"seed{s}"] = Js
        log(f"{name}: seed {s}, J(K) = {np.round(Js, 3).tolist()}")
    ok = [K for K in KS if out["byK"][str(K)]["J"] >= C_THRESHOLD]
    kh = max(ok) if ok else 1; out["K_J3"] = kh
    # ---- comparison rules (Path 2)
    sel = CR.select_all(X, kmax=cfg["kmax"])
    out["khat_computed"] = {r: int(k) for r, (k, _) in sel.items()}
    Xs_ = (X - X.mean(0)) / X.std(0)
    path2 = {}
    lj = np.array(out["byK"][str(kh)]["labels"]) if kh > 1 else np.zeros(n, int)
    path2["J>=3"] = dict(K=kh, min_ssmd=(out["byK"][str(kh)]["J"] if kh > 1 else None))
    for rule, (K, _) in sel.items():
        l = np.zeros(n, int) if K == 1 else (gmm(X, K) if rule == "BIC" else km(Xs_, K))
        path2[rule] = dict(K=int(K), min_ssmd=min_ssmd(X, l), labels=l.tolist(), sizes=np.bincount(l).tolist())
    if known:
        for rule, v in path2.items():
            l = lj if rule == "J>=3" else np.array(v["labels"])
            v.update(E2E_ARI=float(ari(lab, l)), homogeneity=float(homog(lab, l)))
    out["path2"] = path2
    # ---- data sets with known groups: Table 3 and Path 1 (Table 4)
    if known:
        out["separation_known"] = separation_known(X, lab)
        K0 = out["K_known"]
        p1 = {"KM": km(X, K0), "KM-std": km(Xs_, K0), "GMM": gmm(X, K0), "SSMD k-means": np.array(out["byK"][str(K0)]["labels"])}
        out["path1"] = {m: dict(ARI=float(ari(lab, l)), min_ssmd=min_ssmd(X, l)) for m, l in p1.items()}
        out["path1"]["Known groups"] = dict(ARI=1.0, min_ssmd=min_ssmd(X, y))
    log(f"{name}: K-hat = {kh}; comparison rules {out['khat_computed']}")
    return out


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float) and not np.isfinite(v):
        return "n.d."
    return f"{v:.2f}"


def write_tables():
    t3, t4, t5 = [], [], []
    for name, cfg in SETS.items():
        f = results_path(name)
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        if "separation_known" in r:
            s = r["separation_known"]
            t3.append(dict(data=name, n=r["n"], p=r["p"], groups=len(SETS[name]["groups"]), min_ssmd=fmt(s["min"]),
                           closest_pair=", ".join(s["pair"]), AUC=f"{s['AUC']:.3f}", CV_SSMD=fmt(s["CV"])))
            row = dict(data=name, K=r["K_known"])
            for m, v in r["path1"].items():
                row[m] = fmt(v["min_ssmd"]) if m == "Known groups" else f"{v['ARI']:.2f} ({fmt(v['min_ssmd'])})"
            t4.append(row)
        else:
            t3.append(dict(data=name, n=r["n"], p=r["p"], groups="none", min_ssmd="–", closest_pair="", AUC="–", CV_SSMD="–"))
        for metric in ["K", "min_ssmd", "homogeneity"]:
            if metric == "homogeneity" and "separation_known" not in r:
                continue
            row = dict(data=name, metric=metric)
            for rule in ["J>=3", "Elbow", "Silhouette", "CH", "Gap", "BIC"]:
                v = r["path2"][rule]
                row[rule] = v[metric] if metric == "K" else fmt(v[metric])
            t5.append(row)
    os.makedirs(RESULTS, exist_ok=True)
    pd.DataFrame(t3).to_csv(os.path.join(RESULTS, "table3.csv"), index=False)
    pd.DataFrame(t4).to_csv(os.path.join(RESULTS, "table4.csv"), index=False)
    pd.DataFrame(t5).to_csv(os.path.join(RESULTS, "table5.csv"), index=False)
    print("tables written to", RESULTS)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args != ["--tables"]:
        for nm in (args or list(SETS)):
            t = time.time()
            r = analyse(nm)
            json.dump(r, open(results_path(nm), "w"), default=float)
            print(f"{nm}: done in {time.time() - t:.0f} s", flush=True)
    write_tables()
