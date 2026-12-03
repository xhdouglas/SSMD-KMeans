"""Data sets of Section 4 and shared settings."""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
DATA = os.environ.get("SSMD_DATA_DIR", os.path.join(HERE, "data"))
RESULTS = os.environ.get("SSMD_RESULTS_DIR", os.path.join(HERE, "results"))
FIGS = os.path.join(HERE, "figures")

N_INIT = 30          # k-means++ starts per coordinate system: 4 x 30 = 120 starts
SEEDS = (1, 2, 3)    # seed 1 is reported; seeds 2 and 3 are the two further sets of starts
C_THRESHOLD = 3.0

# name: file, tag, known groups in display order (None: no known groups), K_max, K for Path 1, no-cluster replicates
SETS = {
    "Body dimensions": dict(file="bdims.csv", tag="Body_dimensions", groups=["female", "male"], kmax=8, B=60),
    "DNA methylation": dict(file="methylation.csv", tag="DNA_methylation", groups=["blood", "placenta", "other"], kmax=10, B=100),
    "Dermatology": dict(file="dermatology.csv", tag="Dermatology", kmax=8, B=60,
                        groups=["psoriasis", "seb. dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pit. rubra pilaris"]),
    "HCV": dict(file="hcv.csv", tag="HCV", groups=["donor", "hepatitis", "fibrosis", "cirrhosis"], kmax=8, B=60),
    "Diabetes": dict(file="diabetes.csv", tag="Diabetes", groups=None, kmax=8, B=60, path1=3),
    "Breast cancer": dict(file="brca.csv", tag="BRCA", groups=None, kmax=8, B=60),
}
for v in SETS.values():
    v.setdefault("path1", len(v["groups"]) if v["groups"] else None)


def load(name):
    """Variables (n x p array) and the label column (strings; 'none' for data without known groups)."""
    df = pd.read_csv(os.path.join(DATA, SETS[name]["file"]))
    lab = df.pop("label").astype(str).to_numpy()
    return df.to_numpy(float), lab


def results_path(name, kind="paths", ext="json"):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, f"{kind}_{SETS[name]['tag']}.{ext}")
