"""Tables and figures of the simulation study from the results of run_sim.py.

    python analyze_sim.py        -> results/table1.csv, table2A.csv, table2B.csv, tableS4a.csv, tableS4b.csv,
                                    tableS5.csv, summary.txt, figures/fig2_selection.png, figures/figS2_ari.png
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ssmdkmeans.style import apply, C, INK, INK2, GRID

RES = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
METHODS = [("ARI_KM", "k-means"), ("ARI_KMstd", "Standardized k-means"), ("ARI_LDAKM", "LDA-k-means"),
           ("ARI_GMM", "Gaussian mixture"), ("ARI_SSMD", "SSMD k-means")]
RULES = [("Elbow", "Elbow (scree)"), ("Silhouette", "Silhouette"), ("CH", "Calinski–Harabasz"), ("Gap", "Gap statistic"),
         ("BIC", "GMM-BIC"), ("J3", "J(K) ≥ 3")]
SEPS = [("ssmd3", "SSMD 3"), ("sep", "Sep."), ("well", "Well")]
lines = []
KEY = {}


def out(s=""):
    print(s); lines.append(s)


def read(kind):
    f = os.path.join(RES, f"{kind}.jsonl")
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


# ----------------------------------------------------------------------------- core design
core = read("core")
if core:
    d = pd.DataFrame(core)
    for r, _ in RULES:
        d[f"kh_{r}"] = d.khat.map(lambda k: k[r]); d[f"ok_{r}"] = d[f"kh_{r}"] == d.K
        d[f"ae_{r}"] = (d[f"kh_{r}"] - d.K).abs(); d[f"e2e_{r}"] = d.E2E.map(lambda e: e[r])
    out(f"Core design: {len(d)} data sets (of 8,100)")
    # Table 2A
    rows = []
    for col, nm in METHODS:
        rows.append(dict(Method=nm, **{c: round(d[d["cov"] == c][col].mean(), 2) for c in ("S1", "S2", "S3")}, All=round(d[col].mean(), 2)))
    t2a = pd.DataFrame(rows); t2a.to_csv(os.path.join(RES, "table2A.csv"), index=False); out("\nTable 2A\n" + t2a.to_string(index=False))
    # Table 2B
    rows = []
    for r, nm in RULES:
        row = dict(Rule=nm)
        for c in ("S1", "S2", "S3"):
            row[c] = round(100 * d[d["cov"] == c][f"ok_{r}"].mean())
        for s, sn in SEPS:
            row[sn] = round(100 * d[d.sep == s][f"ok_{r}"].mean())
        row.update(All=round(100 * d[f"ok_{r}"].mean()), MAE=round(d[f"ae_{r}"].mean(), 2), E2E_ARI=round(d[f"e2e_{r}"].mean(), 2))
        rows.append(row)
    KEY["table2A"] = t2a.set_index("Method").to_dict("index")
    t2b = pd.DataFrame(rows); KEY["table2B"] = {r["Rule"]: r for r in rows}; t2b.to_csv(os.path.join(RES, "table2B.csv"), index=False); out("\nTable 2B\n" + t2b.to_string(index=False))
    # numbers quoted in the text
    s2 = d[d["cov"] == "S2"]; s23 = s2[s2.sep == "ssmd3"]
    out("\nText (Section 3, S3)")
    out("  S2, min SSMD 3: SSMD k-means %.2f, k-means %.2f, GMM %.2f" % (s23.ARI_SSMD.mean(), s23.ARI_KM.mean(), s23.ARI_GMM.mean()))
    KEY.update(n_core=len(d), s2_ssmd3=dict(SSMD=s23.ARI_SSMD.mean(), KM=s23.ARI_KM.mean(), GMM=s23.ARI_GMM.mean()),
               by_p=dict(KM=d.groupby("p").ARI_KM.mean().to_dict(), SSMD=d.groupby("p").ARI_SSMD.mean().to_dict()),
               byK_J3={int(k): float(v) for k, v in (100 * d.groupby("K").ok_J3.mean()).items()},
               over=int((d.kh_J3 > d.K).sum()), under=int((d.kh_J3 < d.K).sum()),
               over_by={f"K{k[0]}p{k[1]}": int(v) for k, v in d[d.kh_J3 > d.K].groupby(["K", "p"]).size().items()},
               ssmd3_err=int(((d.sep == "ssmd3") & (d.kh_J3 != d.K)).sum()), ssmd3_under=int(((d.sep == "ssmd3") & (d.kh_J3 < d.K)).sum()),
               hi=dict(ok=float(100 * d[d.sep != "ssmd3"].ok_J3.mean()), e2e=float(d[d.sep != "ssmd3"].e2e_J3.mean())),
               popmin={k: v for k, v in d.groupby("sep").pop_min_ssmd.agg(["min", "max"]).to_dict("index").items()})
    out("  by p, all structures: k-means %s; SSMD k-means %s" % (d.groupby("p").ARI_KM.mean().round(2).to_dict(), d.groupby("p").ARI_SSMD.mean().round(2).to_dict()))
    h = d[(d.K == 2) & (d.p == 10) & (d["cov"] == "S1") & (d.bal == "unbal") & (d.sep == "ssmd3")]
    out("  K = 2, p = 10, S1, unbalanced, min SSMD 3: SSMD k-means %.2f, k-means %.2f" % (h.ARI_SSMD.mean(), h.ARI_KM.mean()))
    KEY["hard"] = dict(SSMD=h.ARI_SSMD.mean(), KM=h.ARI_KM.mean())
    out("  J >= 3 by true K: %s" % (100 * d.groupby("K").ok_J3.mean()).round().to_dict())
    out("  J >= 3, K-hat > K in %d data sets; K-hat < K in %d (min SSMD 3: %d of %d errors are underestimates)"
        % ((d.kh_J3 > d.K).sum(), (d.kh_J3 < d.K).sum(), ((d.sep == "ssmd3") & (d.kh_J3 < d.K)).sum(), ((d.sep == "ssmd3") & (d.kh_J3 != d.K)).sum()))
    hi = d[d.sep != "ssmd3"]
    out("  separation above 4: J >= 3 correct %.0f%%, E2E ARI %.2f" % (100 * hi.ok_J3.mean(), hi.e2e_J3.mean()))
    out("  population min SSMD by level: %s" % d.groupby("sep").pop_min_ssmd.agg(["min", "max"]).round(2).to_dict("index"))
    # Figure 2: percentage selecting the true K, by separation level (panels), rule (rows) and true K (bars)
    apply()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    y0 = np.arange(len(RULES))[::-1]
    for ax, (s, sn) in zip(axes, [("ssmd3", "Min SSMD = 3"), ("sep", "Separated (min SSMD ≈ 4.2)"), ("well", "Well separated (≈ 5.6)")]):
        for i, K in enumerate((2, 3, 5)):
            v = [100 * d[(d.sep == s) & (d.K == K)][f"ok_{r}"].mean() for r, _ in RULES]
            ax.barh(y0 + (1 - i) * 0.26, v, 0.24, color=C[i], label=f"True K = {K}")
        ax.set_xlim(0, 100); ax.set_xlabel("% selecting the true K"); ax.set_title(sn, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y0, [nm for _, nm in RULES])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False); fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "fig2_selection.png"), dpi=300); plt.close(fig)
    # Figure S2: mean ARI with 95% confidence intervals, by separation level (panels), structure and method
    labels = ["KM", "KM-std", "LDA-KM", "GMM", "SSMD-KM"]; colors = [C[0], C[1], C[3], C[4], C[5]]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
    for ax, (s, sn) in zip(axes, [("ssmd3", "Min SSMD = 3"), ("sep", "Separated (min SSMD ≈ 4.2)"), ("well", "Well separated (≈ 5.6)")]):
        for i, (col, _) in enumerate(METHODS):
            for j, c in enumerate(("S1", "S2", "S3")):
                v = d[(d.sep == s) & (d["cov"] == c)][col]; m, h_ = v.mean(), 1.96 * v.std() / np.sqrt(len(v))
                ax.errorbar(j + (i - 2) * 0.15, m, yerr=h_, fmt="o", color=colors[i], ms=5, mec="white", mew=0.5,
                            elinewidth=1, label=labels[i] if j == 0 else None)
        ax.set_xticks(range(3), ["S1\nspherical", "S2\ncorrelated", "S3\nunequal"]); ax.set_ylim(0, 1.03); ax.set_title(sn, loc="left")
    axes[0].set_ylabel("Mean ARI (true K)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False); fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, "figS2_ari.png"), dpi=300); plt.close(fig)

# ----------------------------------------------------------------------------- Table 1
t1, nr = read("table1"), read("nullref")
if t1:
    J = pd.DataFrame([r["J"] for r in t1]).astype(float)
    rows = [dict(row="Three true clusters", **J.mean().round(2).to_dict())]
    if nr:
        N = pd.DataFrame([r["J"] for r in nr if r["n"] == 300 and r["p"] == 5]).astype(float)
        rows.append(dict(row=f"No cluster structure ({len(N)} data sets)", **N.mean().round(2).to_dict()))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(RES, "table1.csv"), index=False); out("\nTable 1\n" + t.to_string(index=False))
    out("  J(2) > J(3) in %.0f%%; K-hat = 3 in %d of %d" % (100 * (J["2"] > J["3"]).mean(), sum(r["khat"] == 3 for r in t1), len(t1)))
    KEY["table1"] = dict(rows=rows, J2gtJ3=float(100 * (J["2"] > J["3"]).mean()), khat3=sum(r["khat"] == 3 for r in t1), n=len(t1))

# ----------------------------------------------------------------------------- null reference
if nr:
    N = pd.DataFrame([dict(n=r["n"], p=r["p"], mx=np.nanmax([v if v is not None else np.nan for v in r["J"].values()]),
                           mn=np.nanmin([v if v is not None else np.nan for v in r["J"].values()])) for r in nr])
    g = N.groupby(["n", "p"]).mx.agg(["count", "mean", lambda v: np.quantile(v, 0.95), "max"]).round(2)
    g.columns = ["data sets", "mean max J", "95th percentile max J", "largest J"]
    g.to_csv(os.path.join(RES, "null_reference_summary.csv")); out("\nNo-cluster reference (max over K of J(K))\n" + g.to_string())
    out("  %d data sets; J(K) >= 3 in %d; range of J(K) %.2f to %.2f" % (len(N), (N.mx >= 3).sum(), N.mn.min(), N.mx.max()))
    KEY["nullref"] = dict(n=len(N), ge3=int((N.mx >= 3).sum()), jmin=float(N.mn.min()), jmax=float(N.mx.max()),
                          p95max=float(g["95th percentile max J"].max()), table=g.reset_index().to_dict("records"))

# ----------------------------------------------------------------------------- sensitivity
sens = read("sens")
if sens:
    d = pd.DataFrame(sens); order = ["reference", "noise5", "noise20", "scale100", "t5", "skew", "outliers", "small"]
    names = dict(reference="Reference", noise5="+5 noise variables", noise20="+20 noise variables", scale100="One variable ×100",
                 t5="Multivariate t (5 df)", skew="Skew-normal", outliers="5% outliers", small="n_k = 30, p = 20")
    a = d.groupby("scenario")[["ARI_KM", "ARI_GMM", "ARI_SSMD"]].mean().reindex(order).round(2)
    a.index = [names[i] for i in a.index]; a.columns = ["KM", "GMM", "SSMD-KM"]
    a.to_csv(os.path.join(RES, "tableS4a.csv")); out("\nTable S4a\n" + a.to_string())
    for r in ("Elbow", "Gap", "BIC", "J3"):
        d[f"ok_{r}"] = d.khat.map(lambda k: k[r] == 3); d[f"e2e_{r}"] = d.E2E.map(lambda e: e[r])
    b = pd.DataFrame({"Elbow": 100 * d.groupby("scenario").ok_Elbow.mean(), "Gap": 100 * d.groupby("scenario").ok_Gap.mean(),
                      "GMM-BIC": 100 * d.groupby("scenario").ok_BIC.mean(), "J >= 3": 100 * d.groupby("scenario").ok_J3.mean(),
                      "E2E: elbow + KM": d.groupby("scenario").e2e_Elbow.mean(), "E2E: J >= 3 + SSMD-KM": d.groupby("scenario").e2e_J3.mean()}).reindex(order)
    b = b.round({"Elbow": 0, "Gap": 0, "GMM-BIC": 0, "J >= 3": 0, "E2E: elbow + KM": 2, "E2E: J >= 3 + SSMD-KM": 2})
    b.index = [names[i] for i in b.index]; b.to_csv(os.path.join(RES, "tableS4b.csv")); out("\nTable S4b\n" + b.to_string())
    kh = d.assign(k=d.khat.map(lambda k: k["J3"])).groupby("scenario").k.value_counts(normalize=True).mul(100).round().unstack(fill_value=0)
    out("\nJ >= 3: distribution of K-hat (%) by scenario\n" + kh.reindex(order).to_string())
    KEY["S4a"] = a.to_dict("index"); KEY["S4b"] = b.to_dict("index"); KEY["S4kh"] = kh.reindex(order).to_dict("index")

# ----------------------------------------------------------------------------- null scenarios
ns = read("nullsc")
if ns:
    d = pd.DataFrame(ns)
    rows = []
    for kind in ("spherical", "correlated"):
        e = d[d.kind == kind]
        rows.append(dict(null=kind, **{nm: round(100 * np.mean([k[r] >= 2 for k in e.khat])) for r, nm in RULES}))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(RES, "tableS5.csv"), index=False); out("\nTable S5 (% with K-hat >= 2)\n" + t.to_string(index=False))
    mx = [np.nanmax([v for v in r["J"].values() if v is not None]) for r in ns]
    out("  mean of max_K J(K): %.2f; largest %.2f" % (np.mean(mx), np.max(mx)))
    KEY["S5"] = dict(rows=rows, mean_max=float(np.mean(mx)), max=float(np.max(mx)))

open(os.path.join(RES, "summary.txt"), "w").write("\n".join(lines) + "\n")
json.dump(KEY, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
