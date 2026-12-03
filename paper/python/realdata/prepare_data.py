"""Prepare the six data sets of Section 4 (the processed files used in the paper are already in data/).

    python prepare_data.py public [out_dir]             body dimensions, DNA methylation, diabetes (downloaded)
    python prepare_data.py dermatology <file> [out_dir]  UCI 'dermatology.data' (https://doi.org/10.24432/C5FK5P)
    python prepare_data.py hcv <file> [out_dir]          UCI 'hcvdat0.csv'      (https://doi.org/10.24432/C5D612)
    python prepare_data.py brca <folder> [out_dir]       TCGA-BRCA files from the GDC hub of UCSC Xena:
                                                          expr.tsv.gz  (TCGA-BRCA.star_tpm.tsv.gz),
                                                          clin.tsv.gz  (TCGA-BRCA.clinical.tsv.gz),
                                                          surv.tsv.gz  (TCGA-BRCA.survival.tsv.gz)

Processing (Section 4.1 of the manuscript)
  Body dimensions  openintro::bdims: 21 diameters and girths, weight and height (23 variables); label = sex.
  DNA methylation  datamicroarray 'christensen' (217 samples x 1,413 CpG sites): first five principal components of
                   the centred data; label = tissue (blood, placenta, other).
  Dermatology      34 features of 366 patients; the 8 missing ages are replaced by the median age; first five
                   principal components of the standardized features; label = diagnosis.
  HCV              age and ten blood tests; the 7 suspect donors and the 26 records with a missing value are removed;
                   variables analysed as log(1 + x); sex not used; label = category.
  Diabetes         scikit-learn load_diabetes(scaled=False): age, BMI, mean arterial pressure, total and HDL
                   cholesterol, log triglycerides and glucose (LDL and the ratio TC/HDL, and sex, not used); outcome =
                   disease progression one year after baseline (diabetes_outcome.csv).
  Breast cancer    primary tumours of women (one per patient, vial 01A); log2(TPM + 1) of the genes with mean
                   expression above 1; the 2,000 (also 1,000 and 5,000) most variable genes; first five (also three
                   and eight) principal components of the centred data; outcomes and marker genes in separate files.
"""
import os, sys, io, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"
URL = {"bdims": f"{RD}/openintro/bdims.csv",
       "christensen": "https://raw.githubusercontent.com/ramhiser/datamicroarray/master/data/christensen.RData"}
DERM_GROUPS = {1: "psoriasis", 2: "seb. dermatitis", 3: "lichen planus", 4: "pityriasis rosea", 5: "chronic dermatitis",
               6: "pit. rubra pilaris"}


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def _pcs(X, k=5):
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * s[:k]


def _pc_frame(T, label):
    return pd.DataFrame(T, columns=[f"PC{i}" for i in range(1, T.shape[1] + 1)]).assign(label=label)


def public(out):
    os.makedirs(out, exist_ok=True)
    b = pd.read_csv(io.BytesIO(_get(URL["bdims"])))
    v = [c for c in b.columns if c not in ("rownames", "age", "sex")]
    b[v].assign(label=np.where(b["sex"] == 1, "male", "female")).to_csv(f"{out}/bdims.csv", index=False)

    import rdata, tempfile                     # pip install rdata
    with tempfile.NamedTemporaryFile(suffix=".RData", delete=False) as f:
        f.write(_get(URL["christensen"])); path = f.name
    d = rdata.read_rda(path)["christensen"]; os.remove(path)
    _pc_frame(_pcs(np.asarray(d["x"], float)), np.asarray(d["y"]).astype(str)).to_csv(f"{out}/methylation.csv", index=False)

    from sklearn.datasets import load_diabetes
    D = load_diabetes(scaled=False, as_frame=True)
    F = D.frame.rename(columns={"bp": "map", "s1": "tc", "s3": "hdl", "s5": "log_tg", "s6": "glucose"})
    F[["age", "bmi", "map", "tc", "hdl", "log_tg", "glucose"]].assign(label="none").to_csv(f"{out}/diabetes.csv", index=False)
    pd.DataFrame(dict(target=D.target, sex=D.frame["sex"])).to_csv(f"{out}/diabetes_outcome.csv", index=False)
    print("body dimensions, DNA methylation and diabetes written to", out)


def dermatology(src, out):
    d = pd.read_csv(src, header=None, na_values="?")
    X = d.iloc[:, :34].astype(float); X = X.fillna(X.median())
    Z = (X - X.mean()) / X.std(ddof=1)
    T = _pcs(Z.to_numpy())
    _pc_frame(T, d.iloc[:, 34].map(DERM_GROUPS).to_numpy()).to_csv(f"{out}/dermatology.csv", index=False)
    print("dermatology written to", out)


def hcv(src, out):
    d = pd.read_csv(src)
    cat = d["Category"].astype(str)
    d = d[~cat.str.startswith("0s")].dropna(subset=["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"])
    lab = d["Category"].astype(str).str[0].map({"0": "donor", "1": "hepatitis", "2": "fibrosis", "3": "cirrhosis"})
    cols = ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
    np.log1p(d[cols].astype(float)).assign(label=lab.to_numpy()).to_csv(f"{out}/hcv.csv", index=False)
    print("HCV written to", out)


def brca(src, out):
    E = pd.read_csv(f"{src}/expr.tsv.gz", sep="\t", index_col=0)
    c = pd.read_csv(f"{src}/clin.tsv.gz", sep="\t", index_col=0, low_memory=False)
    s = pd.read_csv(f"{src}/surv.tsv.gz", sep="\t", index_col=0)
    cols = [x for x in E.columns if x[13:16] == "01A"]; pat = pd.Series(cols).str[:12]
    cols = [x for x, dup in zip(cols, pat.duplicated()) if not dup]
    g = c.reindex(cols)["gender.demographic"]
    cols = [x for x in cols if g[x] == "female"]; E = E[cols]; c = c.reindex(cols); s = s.reindex(cols)
    print("female primary tumours, one per patient:", len(cols))
    E.index = E.index.str.split(".").str[0]
    X = E.to_numpy(float).T; keep = X.mean(0) > 1; X = X[:, keep]; print("genes with mean expression > 1:", keep.sum())
    for ng in (1000, 2000, 5000):
        Xs = X[:, np.argsort(X.var(0))[::-1][:ng]]; U, sv, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        for k in (3, 5, 8):
            if (ng, k) in ((2000, 3), (2000, 5), (2000, 8), (1000, 5), (5000, 5)):
                _pc_frame(U[:, :k] * sv[:k], "none").to_csv(f"{out}/brca_g{ng}_pc{k}.csv", index=False)
    os.replace(f"{out}/brca_g2000_pc5.csv", f"{out}/brca.csv")
    o = pd.DataFrame(index=cols); o["OS.time"] = s["OS.time"]; o["OS"] = s["OS"]
    o["stage"] = c["ajcc_pathologic_stage.diagnoses"]; o["age"] = c.get("age_at_index.demographic")
    o.to_csv(f"{out}/brca_outcome.csv")
    G = dict(ESR1="ENSG00000091831", PGR="ENSG00000082175", FOXA1="ENSG00000129514", GATA3="ENSG00000107485",
             ERBB2="ENSG00000141736", GRB7="ENSG00000141738", KRT5="ENSG00000186081", KRT14="ENSG00000186847",
             FOXC1="ENSG00000054598", MKI67="ENSG00000148773")
    pd.DataFrame({k: E.loc[v].values for k, v in G.items()}, index=cols).to_csv(f"{out}/brca_markers.csv")
    print("breast cancer written to", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "public":
        public(a[1] if len(a) > 1 else os.path.join(HERE, "data"))
    elif a[0] in ("dermatology", "hcv", "brca"):
        globals()[a[0]](a[1], a[2] if len(a) > 2 else os.path.join(HERE, "data"))
    else:
        raise SystemExit(__doc__)
