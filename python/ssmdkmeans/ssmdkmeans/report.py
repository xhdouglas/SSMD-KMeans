"""SSMD k-means report for a user's own data set: one call fits SSMD k-means for K = 2..K_max, applies Path 1 (a preset
number of subgroups) and Path 2 (the threshold rule K-hat = max{K : J(K) >= c}), simulates the no-cluster reference
distribution of J(K), and writes a multi-panel figure and a set of tables.

* Data with known groups (``groups`` given): a figure in the style of Figures 4 and 5 of the paper -
  A first two principal components coloured by known group, B J(K) with the no-cluster reference, C maximized SSMD
  between every pair of known groups, then consecutive pairs of the Path 2 subgroups (clusters 1 vs 2, 2 vs 3, ...)
  on their maximized-SSMD directions - and tables corresponding to Tables 3, 4 and 5 (SSMD k-means only).
* Data without known groups: a figure in the style of Figures 7 and 8 - A principal components coloured by the Path 2
  subgroups, B J(K), C the Path 2 subgroups on their maximized-SSMD direction (or, when Path 2 finds no subgroups and
  a K is preset, the consecutive pairs of the Path 1 subgroups), and optionally D variables not used in forming the
  subgroups (for example marker genes or outcomes), by subgroup.

Reference: Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import norm, kruskal

from . import core
from .api import ssmd_path, null_reference

__all__ = ["ssmd_report", "SSMDReport", "known_group_separation"]


# ----------------------------------------------------------------------------- helpers
def _order_clusters(l, lab, groups):
    """Renumber clusters 0..K-1: by the known group to which most members belong (in the order of the known
    groups), then by size; without known groups, by size."""
    l = np.asarray(l)
    K = int(l.max()) + 1
    sizes = np.bincount(l, minlength=K)
    if groups is None:
        key = [(-sizes[k], k) for k in range(K)]
    else:
        maj = [groups.index(pd.Series(lab[l == k]).value_counts().index[0]) for k in range(K)]
        key = [(maj[k], -sizes[k], k) for k in range(K)]
    order = sorted(range(K), key=lambda k: key[k])
    new = {old: i for i, old in enumerate(order)}
    return np.array([new[v] for v in l])


def _min_ssmd(X, labels):
    """Minimum pairwise maximized SSMD of a partition (covariances shrunk toward S_W, as for J); nan if a cluster has
    fewer than p + 1 observations; None for a single cluster."""
    u, lab = np.unique(labels, return_inverse=True)
    K, p = len(u), X.shape[1]
    if K < 2:
        return None
    sizes, means, covs = core.cluster_stats(X, lab, K)
    if np.min(sizes) < p + 1:
        return float("nan")
    return float(core.pairwise_maxssmd(means, core.reg_cov(covs, sizes, p))[1].min())


def _pairwise(X, labels, K):
    sizes, means, covs = core.cluster_stats(X, labels, K)
    return core.pairwise_maxssmd(means, core.reg_cov(covs, sizes, X.shape[1]))[0]


def known_group_separation(X, y, groups=None, folds=10, seed=1):
    """Separation of the known groups (Table 3 of the paper): maximized SSMD between every pair of known groups
    (group means and unshrunk covariance matrices), its minimum over pairs, AUC = Phi(min SSMD), and the
    cross-validated minimum SSMD (direction estimated on the training folds, SSMD of the scores of the held-out
    observations).  Returns dict(matrix=DataFrame, min, pair, AUC, CV)."""
    X = np.asarray(X, float); y = np.asarray(y)
    groups = list(groups) if groups is not None else sorted(pd.unique(y))
    k = len(groups); Mx = np.full((k, k), np.nan)
    for i, g in enumerate(groups):
        for j in range(i + 1, k):
            A, B = X[y == g], X[y == groups[j]]
            try:
                d = A.mean(0) - B.mean(0); S = np.cov(A.T) + np.cov(B.T)
                Mx[i, j] = Mx[j, i] = float(np.sqrt(d @ np.linalg.solve(np.atleast_2d(S), d)))
            except np.linalg.LinAlgError:
                pass
    iu = np.triu_indices(k, 1)
    if np.all(np.isnan(Mx[iu])):
        q = None
    else:
        q = int(np.nanargmin(Mx[iu]))

    def cv_pair(g, h):
        rng = np.random.default_rng(seed); idx = np.where((y == g) | (y == h))[0]; rng.shuffle(idx)
        score = np.empty(len(idx)); fold = np.arange(len(idx)) % folds
        for f in range(folds):
            tr, te = idx[fold != f], idx[fold == f]
            A, B = X[tr][y[tr] == g], X[tr][y[tr] == h]
            S = np.atleast_2d(np.cov(A.T) + np.cov(B.T)); a = np.linalg.solve(S, A.mean(0) - B.mean(0))
            a = a / np.sqrt(a @ S @ a)
            score[fold == f] = (X[te] - (A.mean(0) + B.mean(0)) / 2) @ a
        yy = y[idx]; sa, sb = score[yy == g], score[yy == h]
        return float((sa.mean() - sb.mean()) / np.sqrt(sa.var(ddof=1) + sb.var(ddof=1)))

    try:
        cv = min(cv_pair(groups[i], groups[j]) for i, j in zip(*iu))
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
        cv = float("nan")
    mn = float(Mx[iu][q]) if q is not None else float("nan")
    return dict(matrix=pd.DataFrame(Mx, index=groups, columns=groups), min=mn,
                pair=(groups[iu[0][q]], groups[iu[1][q]]) if q is not None else None,
                AUC=float(norm.cdf(mn)) if np.isfinite(mn) else float("nan"), CV=cv)


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def _homog(a, b):
    from sklearn.metrics import homogeneity_score
    return float(homogeneity_score(a, b))


# ----------------------------------------------------------------------------- result object
@dataclass
class SSMDReport:
    """Results of :func:`ssmd_report`.  Clusters are numbered 1..K (by majority known group, then by size; without
    known groups, by size).  ``tables`` holds the tables as pandas DataFrames; ``files`` lists what was written."""
    name: str
    X: np.ndarray                      # analysed data (n x p)
    variables: list
    groups: list                       # known groups, in order (None if no known groups)
    y: np.ndarray                      # known group of each observation (None)
    short: list                        # short names of the known groups, used in the figure
    c: float
    K_max: int
    K_preset: int                      # Path 1 (None if not preset)
    J: pd.Series                       # J(K), K = 2..K_max
    K_hat: int                         # Path 2
    labels: dict                       # {K: cluster labels 1..K}
    null: np.ndarray = None            # B x (K_max - 1) no-cluster reference of J(K) (None if B = 0)
    pc_scores: np.ndarray = None       # first two principal components for panel A
    pc_labels: tuple = ("PC1", "PC2")
    original: pd.DataFrame = None      # variables before the optional PCA step
    external: pd.DataFrame = None
    index: pd.Index = None
    tables: dict = field(default_factory=dict)
    files: list = field(default_factory=list)
    figure: object = None

    @property
    def labels_path2(self):
        return self.labels.get(self.K_hat) if self.K_hat > 1 else np.ones(len(self.X), int)

    @property
    def labels_path1(self):
        return self.labels.get(self.K_preset) if self.K_preset else None

    def summary(self):
        """Short text summary of Path 1 and Path 2."""
        t = [f"SSMD k-means report: {self.name} (n = {self.X.shape[0]}, p = {self.X.shape[1]})"]
        t.append("J(K): " + ", ".join(f"K={K}: {v:.2f}" for K, v in self.J.items() if np.isfinite(v)))
        if self.null is not None:
            mx = np.nanmax(np.where(np.isfinite(self.null), self.null, np.nan), axis=1)
            t.append(f"No-cluster reference ({len(self.null)} data sets): 95th percentile of max_K J(K) = "
                     f"{np.nanpercentile(mx, 95):.2f} (threshold c = {self.c:g})")
        if self.K_hat > 1:
            t.append(f"Path 2 (c = {self.c:g}): K-hat = {self.K_hat} subgroups, every pair separated by SSMD >= "
                     f"{self.J[self.K_hat]:.2f}; sizes " + ", ".join(map(str, np.bincount(self.labels_path2)[1:])))
        else:
            t.append(f"Path 2 (c = {self.c:g}): K-hat = 1, no subgroups separated at SSMD >= {self.c:g}")
        if self.K_preset:
            t.append(f"Path 1 (preset K = {self.K_preset}): J(K) = {self.J[self.K_preset]:.2f}")
        if self.groups is not None:
            s = self.tables.get("known_groups")
            if s is not None:
                r = s.iloc[0]
                t.append(f"Known groups: {len(self.groups)}; minimum maximized SSMD = {r['min_SSMD']:.2f} "
                         f"({r['closest_pair']}), AUC = {r['AUC']:.3f}")
            for k, nm in (("path1", "Path 1"), ("path2", "Path 2")):
                if k in self.tables and "ARI" in self.tables[k]:
                    r = self.tables[k].iloc[0]
                    t.append(f"{nm} vs known groups: ARI = {r['ARI']:.2f}, homogeneity = {r['homogeneity']:.2f}")
        return "\n".join(t)

    def __repr__(self):
        return self.summary()


# ----------------------------------------------------------------------------- main entry point
def ssmd_report(X, groups=None, *, name="Data", K_max=8, c=3.0, K_preset=None, n_init=30, seed=1, refine=True,
                B=60, n_jobs=1, pca=None, pca_standardize=True, group_order=None, short_names=None, external=None,
                external_scale="raw", outdir=None, prefix=None, formats=("png", "pdf"), dpi=300,
                excel=True, plot=True, verbose=True):
    """Apply SSMD k-means to a data set and write the figure and tables of the report.

    Parameters
    ----------
    X : DataFrame or array (n x p)
        Numeric variables used to form the subgroups (rows: observations).  Rows with missing values are dropped.
    groups : array-like, or the name of a column of X, optional
        Known group of each observation.  If given, the report compares the subgroups with the known groups
        (figure like Figures 4 and 5 of the paper); if None, figure like Figures 7 and 8.
    name : str
        Name of the data set, used in titles and file names.
    K_max : int
        Largest number of clusters examined (K = 2..K_max).  Increase it if K-hat = K_max (Section 2.4).
    c : float
        Preset SSMD threshold of Path 2 (3 by default: AUC = Phi(3) = 0.999 for two normal subgroups).
    K_preset : int, optional
        Number of subgroups preset for Path 1.  Default: the number of known groups (none without known groups).
    n_init : int
        k-means++ starts in each of the four affine-invariant coordinate systems (4 x n_init starts).
    seed : int
        Random seed.
    B : int
        Number of simulated no-cluster data sets for the reference distribution of J(K) (0 to skip).  It is the
        slowest step; n_jobs = -1 uses all cores.
    pca : int, optional
        If given, the subgroups are formed from the first ``pca`` principal components of X (standardized first if
        ``pca_standardize``); useful when p is large relative to n (every cluster needs more than p observations).
    pca_standardize : bool
        Standardize the variables before principal components are computed, both for ``pca`` and for panel A of the
        figure (default True).  Use False when the variables are on a common scale, e.g. already principal
        components.  SSMD k-means itself is affine invariant, so this does not change the subgroups.
    group_order, short_names : list, optional
        Order of the known groups and short names used in the figure (same order).
    external : DataFrame, optional
        Variables not used in forming the subgroups (for example marker genes or outcomes), rows aligned with X.
        They are summarized by subgroup (table and an extra figure panel).
    external_scale : "raw" or "z"
        Show the external variables on their own scale or standardized.
    outdir : str, optional
        Output folder for the figure, the tables (CSV files, and one Excel workbook if openpyxl is installed) and a
        text summary.  The default, None, writes no files; the figure is returned in ``SSMDReport.figure``.
    prefix : str, optional
        File-name prefix (default: name with spaces replaced by underscores).
    formats : tuple
        Figure formats, e.g. ("png", "pdf").
    excel : bool
        Also write all tables to one Excel workbook (requires openpyxl).
    plot : bool
        Draw the figure.

    Returns
    -------
    SSMDReport
    """
    # ---- data
    gname = None
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        if isinstance(groups, str) and groups in df.columns:
            gname = groups; groups = df.pop(groups)
    else:
        X = np.asarray(X, float)
        df = pd.DataFrame(X, columns=[f"x{j + 1}" for j in range(X.shape[1])])
    nonnum = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]
    if nonnum:
        raise ValueError(f"non-numeric columns in X: {nonnum}; pass the known groups with groups=")
    keep = df.notna().all(1).to_numpy()
    if groups is not None:
        g = pd.Series(np.asarray(groups, dtype=object)).reset_index(drop=True)
        keep &= g.notna().to_numpy()
    if external is not None:
        external = pd.DataFrame(external).reset_index(drop=True)
        if len(external) != len(df):
            raise ValueError("external must have one row per observation of X")
    if verbose and (~keep).sum():
        print(f"{(~keep).sum()} observations with missing values dropped")
    index = df.index[keep]
    df = df[keep].reset_index(drop=True)
    if external is not None:
        external = external[keep].reset_index(drop=True)
    original = df.copy()
    Xo = df.to_numpy(float)
    y = None; G = None; short = None
    if groups is not None:
        y = g[keep].astype(str).to_numpy()
        if group_order is not None:
            G = [str(v) for v in group_order]
            if set(G) != set(y):
                raise ValueError("group_order must list every known group exactly once")
        elif isinstance(groups, pd.Series) and isinstance(groups.dtype, pd.CategoricalDtype):
            G = [str(v) for v in groups.cat.categories if str(v) in set(y)]
        else:
            G = sorted(set(y))
        short = list(short_names) if short_names is not None else G
        if len(short) != len(G):
            raise ValueError("short_names must have one entry per known group")
        if len(G) < 2:
            G = y = short = None
    # ---- optional PCA, and the principal components shown in panel A
    if pca:
        Z = (Xo - Xo.mean(0)) / (Xo.std(0, ddof=1) if pca_standardize else 1.0)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        ve = 100 * s ** 2 / (s ** 2).sum()
        Xa = U[:, :pca] * s[:pca]
        variables = [f"PC{j + 1}" for j in range(pca)]
        T = Xa[:, :2]
        pcl = (f"PC1 ({ve[0]:.0f}%)", f"PC2 ({ve[1]:.0f}%)")
    else:
        Xa = Xo; variables = list(df.columns)
        Z = (Xa - Xa.mean(0)) / (Xa.std(0, ddof=1) if pca_standardize else 1.0)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False); ve = 100 * s ** 2 / (s ** 2).sum()
        T = U[:, :2] * s[:2] if Xa.shape[1] >= 2 else np.c_[Z[:, 0], np.zeros(len(Z))]
        pcl = (f"PC1 ({ve[0]:.0f}%)", f"PC2 ({ve[1]:.0f}%)" if len(ve) > 1 else "PC2")
    n, p = Xa.shape
    if K_preset is None and G is not None:
        K_preset = len(G)
    if K_preset is not None and K_preset > K_max:
        K_max = int(K_preset)
    K_max = int(K_max)
    if n < 2 * (p + 1):
        raise ValueError(f"n = {n} is too small for p = {p}: every cluster needs at least p + 1 observations; "
                         "use fewer variables or the pca= option")
    # ---- SSMD k-means, K = 2..K_max
    if verbose:
        print(f"{name}: SSMD k-means for K = 2..{K_max} (n = {n}, p = {p}, {4 * n_init} starts)", flush=True)
    P = ssmd_path(Xa, K_max=K_max, c=c, n_init=n_init, seed=seed, refine=refine, verbose=verbose)
    J = pd.Series({K: float(v) for K, v in P["J"].items()}, name="J")
    labels = {K: _order_clusters(l, y, G) + 1 for K, l in P["labels"].items() if l is not None}
    K_hat = P["K_hat"]
    if verbose and K_hat == K_max:
        print(f"  note: K-hat = K_max = {K_max}; consider a larger K_max (Section 2.4 of the paper)")
    null = None
    if B and B > 0:
        if verbose:
            print(f"  no-cluster reference: {B} simulated data sets (n = {n}, p = {p})", flush=True)
        null = null_reference(n, p, K_max=K_max, B=B, n_init=n_init, n_jobs=n_jobs)
    R = SSMDReport(name=name, X=Xa, variables=variables, groups=G, y=y, short=short, c=c, K_max=K_max,
                   K_preset=K_preset, J=J, K_hat=K_hat, labels=labels, null=null, pc_scores=T, pc_labels=pcl,
                   original=original, external=external, index=index)
    R.tables = make_tables(R)
    # ---- write
    prefix = prefix or "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        for k, t in R.tables.items():
            f = os.path.join(outdir, f"{prefix}_{k}.csv")
            t.to_csv(f, index=k in _INDEXED)
            R.files.append(f)
        if excel:
            try:
                f = os.path.join(outdir, f"{prefix}_tables.xlsx")
                with pd.ExcelWriter(f) as w:
                    for k, t in R.tables.items():
                        t.to_excel(w, sheet_name=k[:31], index=k in _INDEXED)
                R.files.append(f)
            except ImportError:
                if verbose:
                    print("  openpyxl not installed: Excel workbook not written (CSV files written)")
        f = os.path.join(outdir, f"{prefix}_summary.txt")
        with open(f, "w") as fh:
            fh.write(R.summary() + "\n")
        R.files.append(f)
    if plot:
        from .plots import plot_report
        fig = plot_report(R, external_scale=external_scale)
        R.figure = fig
        if outdir:
            for fmt in formats:
                f = os.path.join(outdir, f"{prefix}_figure.{fmt}")
                fig.savefig(f, dpi=dpi, bbox_inches="tight")
                R.files.append(f)
    if verbose:
        print(R.summary())
        if outdir:
            print(f"  {len(R.files)} files written to {os.path.abspath(outdir)}")
    return R


_INDEXED = {"known_ssmd_matrix", "pairwise_ssmd_path1", "pairwise_ssmd_path2", "crosstab_path1", "crosstab_path2",
            "cluster_profile"}


# ----------------------------------------------------------------------------- tables
def _r(v, d=3):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), d)


def make_tables(R):
    """All tables of the report as DataFrames (see the README for their contents)."""
    T = {}
    X, y, G = R.X, R.y, R.groups
    n, p = X.shape
    nullp = None
    if R.null is not None:
        Nl = np.where(np.isfinite(R.null), R.null, np.nan)
        nullp = float(np.nanpercentile(np.nanmax(Nl, 1), 95))
    # 1. summary of the analysis
    s = dict(data=R.name, n=n, p=p, known_groups=len(G) if G else "none", K_max=R.K_max, c=R.c,
             path1_K=R.K_preset if R.K_preset else "not preset", path1_J=_r(R.J.get(R.K_preset)) if R.K_preset else None,
             path2_K_hat=R.K_hat, path2_min_SSMD=_r(R.J[R.K_hat]) if R.K_hat > 1 else None,
             null_B=0 if R.null is None else len(R.null), null_p95_max_J=_r(nullp))
    T["summary"] = pd.DataFrame([s])
    # 2. known groups (Table 3)
    if G:
        sep = known_group_separation(X, y, G)
        T["known_groups"] = pd.DataFrame([dict(data=R.name, n=n, p=p, known_groups=", ".join(G),
                                               min_SSMD=_r(sep["min"]), closest_pair=" vs ".join(sep["pair"]) if sep["pair"] else "",
                                               AUC=_r(sep["AUC"]), CV_SSMD=_r(sep["CV"]))])
        m = sep["matrix"].round(3); m.index = m.columns = R.short
        T["known_ssmd_matrix"] = m
    # 3. J(K) path
    rows = []
    for j, (K, v) in enumerate(R.J.items()):
        r = dict(K=K, J=_r(v), reaches_c=bool(np.isfinite(v) and v >= R.c))
        if K in R.labels:
            r["sizes"] = " ".join(map(str, np.bincount(R.labels[K])[1:]))
        if R.null is not None:
            col = Nl[:, j]
            r.update(null_mean=_r(np.nanmean(col)), null_SD=_r(np.nanstd(col, ddof=1)), null_p95=_r(np.nanpercentile(col, 95)))
        if G and K in R.labels:
            r.update(ARI=_r(_ari(y, R.labels[K])), homogeneity=_r(_homog(y, R.labels[K])))
        r["path"] = ", ".join(([f"Path 1 (preset K)"] if K == R.K_preset else []) + (["Path 2 (K-hat)"] if K == R.K_hat else []))
        rows.append(r)
    T["J_path"] = pd.DataFrame(rows)
    # 4. Path 1 (Table 4) and Path 2 (Table 5), SSMD k-means only
    for key, K in (("path1", R.K_preset), ("path2", R.K_hat)):
        if key == "path1" and not K:
            continue
        lab = R.labels.get(K) if K > 1 else np.ones(n, int)
        r = dict(K=K, min_SSMD=_r(R.J[K]) if K > 1 else None, sizes=" ".join(map(str, np.bincount(lab)[1:])))
        if G:
            r.update(ARI=_r(_ari(y, lab)), homogeneity=_r(_homog(y, lab)))
            if key == "path1":
                yi = np.array([G.index(v) for v in y])
                r["known_groups_min_SSMD"] = _r(_min_ssmd(X, yi))
        T[key] = pd.DataFrame([r])
        if K > 1:
            M = _pairwise(X, lab - 1, K)
            cl = [f"cluster {k + 1}" for k in range(K)]
            T[f"pairwise_ssmd_{key}"] = pd.DataFrame(np.round(M, 3), index=cl, columns=cl)
            if G:
                ct = pd.crosstab(pd.Series(lab, name="cluster").map(lambda k: f"cluster {k}"),
                                 pd.Categorical(y, categories=G, ordered=True))
                ct.columns = list(ct.columns.astype(str)); ct["total"] = ct.sum(1)
                T[f"crosstab_{key}"] = ct
    # 5. profile of the subgroups on the original variables: mean (SD)
    lab = R.labels_path2 if R.K_hat > 1 else (R.labels_path1 if R.K_preset else None)
    if lab is not None:
        O = R.original
        prof = {}
        for k in range(1, lab.max() + 1):
            m = lab == k
            prof[f"cluster {k} (n = {m.sum()})"] = [f"{O[v][m].mean():.3g} ({O[v][m].std(ddof=1):.3g})" for v in O.columns]
        prof["all"] = [f"{O[v].mean():.3g} ({O[v].std(ddof=1):.3g})" for v in O.columns]
        T["cluster_profile"] = pd.DataFrame(prof, index=O.columns)
        # 6. external variables by subgroup
        if R.external is not None:
            rows = []
            for v in R.external.columns:
                e = pd.to_numeric(R.external[v], errors="coerce")
                for k in range(1, lab.max() + 1):
                    x = e[lab == k].dropna()
                    rows.append(dict(variable=v, cluster=k, n=len(x), mean=_r(x.mean()), SD=_r(x.std(ddof=1)), median=_r(x.median()),
                                     Q1=_r(x.quantile(0.25)), Q3=_r(x.quantile(0.75))))
                grp = [e[lab == k].dropna() for k in range(1, lab.max() + 1)]
                try:
                    pv = kruskal(*grp).pvalue if all(len(g_) > 0 for g_ in grp) else np.nan
                except ValueError:
                    pv = np.nan
                for r_ in rows[-lab.max():]:
                    r_["kruskal_p"] = float(pv) if np.isfinite(pv) else None
            T["external_by_cluster"] = pd.DataFrame(rows)
    # 7. assignments
    a = pd.DataFrame({"row": R.index})
    if G:
        a["known_group"] = y
    if R.K_preset and R.K_preset in R.labels:
        a[f"path1_cluster_K{R.K_preset}"] = R.labels[R.K_preset]
    a[f"path2_cluster_K{R.K_hat}"] = R.labels_path2
    for K in sorted(R.labels):
        a[f"cluster_K{K}"] = R.labels[K]
    T["assignments"] = a
    return T
