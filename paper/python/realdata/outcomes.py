"""Outcomes not used in forming the subgroups (Sections 4.6 and S7.2).

Diabetes: disease progression one year after baseline by the three Path 1 subgroups (K = 3); variance explained (R^2)
by the subgroups, by the two k-means clusters of the comparison rules and by the seven measurements as continuous
predictors; one-way analysis of variance.

Breast cancer: overall survival of the Path 2 subgroup (K-hat = 2) against the other tumours: log-rank test, Cox model
adjusted for age and stage (I, II, III, IV, and X or missing as a separate category), test of proportional hazards
(scaled Schoenfeld residuals, log time), hazard ratios over the first 2, 3 and 5 years (follow-up truncated at that
time) and after the third year (patients still followed), the unadjusted hazard ratio over the first three years, and
the expression of the marker genes ESR1 and ERBB2.

Usage:  python outcomes.py           -> results/outcomes.txt
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import f_oneway
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from config import DATA, RESULTS, load, results_path

lines = []


def out(s=""):
    print(s); lines.append(s)


def r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return 1 - ((y - X1 @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def dummies(l):
    u = np.unique(l); return np.column_stack([(l == k).astype(float) for k in u[1:]])


def by_size(l):
    """Renumber clusters by decreasing size (as in the figures for data without known groups)."""
    order = np.argsort(-np.bincount(l)); m = np.empty_like(order); m[order] = np.arange(len(order)); return m[l]


# ----------------------------------------------------------------------------- diabetes
X, _ = load("Diabetes"); y = pd.read_csv(os.path.join(DATA, "diabetes_outcome.csv")).target.to_numpy(float)
P = json.load(open(results_path("Diabetes")))
l3 = by_size(np.array(P["byK"]["3"]["labels"]))
l2 = np.array(P["path2"]["Elbow"]["labels"])
out("Diabetes (n = %d)" % len(y))
out("  Path 1 subgroups (K = 3): sizes %s, mean progression %s" % (np.bincount(l3).tolist(), [round(y[l3 == k].mean()) for k in range(3)]))
out("  one-way ANOVA p = %.1e" % f_oneway(*[y[l3 == k] for k in range(3)]).pvalue)
out("  R^2: subgroups %.2f; two k-means clusters (elbow, silhouette, CH, gap) %.2f; seven measurements %.2f"
    % (r2(y, dummies(l3)), r2(y, dummies(l2)), r2(y, X)))

# ----------------------------------------------------------------------------- breast cancer
P = json.load(open(results_path("Breast cancer")))
l = np.array(P["byK"]["2"]["labels"]); sub = (l == np.argmin(np.bincount(l))).astype(int)
o = pd.read_csv(os.path.join(DATA, "brca_outcome.csv"), index_col=0)
mk = pd.read_csv(os.path.join(DATA, "brca_markers.csv"), index_col=0)
out("\nBreast cancer (n = %d); Path 2 subgroup of %d tumours" % (len(sub), sub.sum()))
out("  ESR1 < 4: %d of the subgroup, %d of the others; ERBB2 > 8: %d and %d"
    % ((mk.ESR1[sub == 1] < 4).sum(), (mk.ESR1[sub == 0] < 4).sum(), (mk.ERBB2[sub == 1] > 8).sum(), (mk.ERBB2[sub == 0] > 8).sum()))
out("  median ESR1 %.1f vs %.1f; median FOXC1 %.1f vs %.1f; median age %.0f vs %.0f"
    % (mk.ESR1[sub == 1].median(), mk.ESR1[sub == 0].median(), mk.FOXC1[sub == 1].median(), mk.FOXC1[sub == 0].median(),
       o.age[sub == 1].median(), o.age[sub == 0].median()))


def stage(s):
    if not isinstance(s, str):
        return "X"
    s = s.replace("Stage ", "")
    for k in ("IV", "III", "II", "I"):
        if s.startswith(k):
            return k
    return "X"


st = o.stage.map(stage).to_numpy()
out("  stage III or IV: %.0f%% of the subgroup, %.0f%% of the others"
    % (100 * np.isin(st[sub == 1], ["III", "IV"]).mean(), 100 * np.isin(st[sub == 0], ["III", "IV"]).mean()))
ok = (o["OS.time"].notna() & (o["OS.time"] > 0)).to_numpy()
d = pd.DataFrame(dict(time=o["OS.time"].to_numpy() / 365.25, E=o["OS"].to_numpy(), sub=sub, age=o.age.to_numpy()))
d = pd.concat([d, pd.get_dummies(pd.Series(st, index=d.index), prefix="st").astype(float).drop(columns="st_I")], axis=1)[ok]
out("  with follow-up: %d (subgroup %d, deaths %d; others %d, deaths %d)"
    % (len(d), d["sub"].sum(), d.E[d["sub"] == 1].sum(), (d["sub"] == 0).sum(), d.E[d["sub"] == 0].sum()))
s1, s0 = d[d["sub"] == 1], d[d["sub"] == 0]
out("  log-rank p (whole follow-up) = %.2f" % logrank_test(s1.time, s0.time, s1.E, s0.E).p_value)
f = CoxPHFitter().fit(d, "time", "E")
out("  proportional hazards for the subgroup (scaled Schoenfeld residuals, log time): p = %.3f"
    % proportional_hazard_test(f, d, time_transform="log").summary.loc["sub", "p"])


def hr(df, cols):
    s = CoxPHFitter().fit(df[cols], "time", "E").summary.loc["sub"]
    return "%.2f (95%% CI %.2f-%.2f), p = %.3f" % (s["exp(coef)"], s["exp(coef) lower 95%"], s["exp(coef) upper 95%"], s["p"])


allc = list(d.columns)
for t in (2, 3, 5):
    b = d.copy(); b["E"] = np.where(b.time > t, 0, b.E); b["time"] = np.minimum(b.time, t)
    out(f"  adjusted HR, first {t} years: " + hr(b, allc))
b = d[d.time > 3]
out(f"  adjusted HR after the third year (n = {len(b)}): " + hr(b, allc))
b = d.copy(); b["E"] = np.where(b.time > 3, 0, b.E); b["time"] = np.minimum(b.time, 3)
out("  unadjusted HR, first 3 years: " + hr(b, ["time", "E", "sub"]))

os.makedirs(RESULTS, exist_ok=True)
open(os.path.join(RESULTS, "outcomes.txt"), "w").write("\n".join(lines) + "\n")
