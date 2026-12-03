# SSMD k-means (Python): reproducing the paper

> This folder reproduces the simulation study and Section 4 of the paper; all results in the paper were computed with
> this code. To apply SSMD k-means to your own data, use the released package (`pip install ssmdkmeans`, or the
> folder `python/ssmdkmeans` at the top of this repository). The scripts here load their own copy of the code in
> `ssmdkmeans/` (version 1.0.0, with the comparison methods), even when the released package is installed.

Python code for

> Zhang, X. D. *SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.*

SSMD k-means is a k-means-type clustering method whose criterion is the strictly standardized mean difference (SSMD).
For every number of clusters K it finds the partition that maximizes **J(K)**, the smallest maximized SSMD between any
pair of clusters, so that every pair of subgroups can be told apart by an optimal linear score. Two paths are
supported:

* **Path 1 (preset number of subgroups):** form K subgroups and report the K × K matrix of pairwise SSMDs.
* **Path 2 (preset separation):** **K̂ = max{K : J(K) ≥ c}**, the largest number of subgroups whose every pair is
  separated by an SSMD of at least c (c = 3 by default: an AUC of at least 0.95 when the difference of the scores is
  unimodal, and 0.9987 under normality), with K̂ = 1 when no K qualifies.

An R implementation is in the companion folder `paper/R/` of the repository.

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

`numba` is optional; it compiles the greedy refinement step (the results are identical, the run is much faster).

## Quick start

```python
from ssmdkmeans import ssmd_path, ssmd_kmeans, pairwise_ssmd, null_reference

res = ssmd_path(X, K_max=8, c=3)          # X: n x p array
res["J"]                                  # {K: J(K)}
res["K_hat"]                              # K-hat = max{K : J(K) >= 3}
labels = res["labels"][res["K_hat"]]
pairwise_ssmd(X, labels)                  # K x K matrix of pairwise maximized SSMD

labels, J = ssmd_kmeans(X, K=3)           # Path 1: a preset number of subgroups

ref = null_reference(n, p, K_max=8, B=60) # no-cluster reference of J(K) for the same n and p
```

Check that the 95th percentile of `ref.max(1)` is below the threshold c before using Path 2 (Section 2.4).
`python examples/quickstart.py` runs a small example.

## Repository layout

| Folder / file | Contents |
|---|---|
| `ssmdkmeans/core.py` | The algorithm (Section 2.2): whitening, ICS starts, SSMD assignment, objective J, greedy refinement, restarts. |
| `ssmdkmeans/api.py` | `ssmd_kmeans`, `ssmd_path`, `pairwise_ssmd`, `null_reference`. |
| `ssmdkmeans/rules.py` | Comparison methods and rules: k-means, LDA-k-means, Gaussian mixture; elbow (Kneedle), silhouette, Calinski–Harabasz, gap, BIC. |
| `simulation/` | Simulation study (Section 3; Supplementary Sections S1–S5). |
| `realdata/` | Application to six biomedical data sets (Section 4; Supplementary Section S6). |

## Reproducing the paper

Run every script from its own folder with `OMP_NUM_THREADS=1`. Every data set and every start has a fixed seed, so
the results are reproducible.

### Simulation study (Section 3, Tables 1–2, Figures 1–2; Supplementary Tables S4–S5, Figures S1–S2)

```bash
cd simulation
python run_sim.py core    # 8,100 data sets (162 settings x 50)      -> results/core.jsonl
python run_sim.py nullref # no-cluster reference, 200 per (n, p)      -> results/nullref.jsonl
python run_sim.py table1  # Table 1 (three true clusters, 100)       -> results/table1.jsonl
python run_sim.py sens    # sensitivity scenarios, 8 x 100           -> results/sens.jsonl
python run_sim.py nullsc  # null scenarios, 2 x 100                  -> results/nullsc.jsonl
python analyze_sim.py     # Tables 1, 2A, 2B, S4a, S4b, S5; Figures 2 and S2; results/summary.txt
python examples.py        # Figure 1 and Supplementary Figure S1
```

`run_sim.py` is resumable (finished data sets are skipped) and uses all cores by default (`python run_sim.py core 4`
uses four). The core design takes about 4 CPU-hours. The raw results of the paper are included in
`simulation/results/`.

| Output | In the paper |
|---|---|
| `results/table1.csv` | Table 1 |
| `results/table2A.csv`, `results/table2B.csv` | Table 2 |
| `figures/fig1_illustration.png` | Figure 1 |
| `figures/fig2_selection.png` | Figure 2 |
| `figures/figS1_examples.png`, `figures/figS2_ari.png` | Supplementary Figures S1, S2 |
| `results/tableS4a.csv`, `results/tableS4b.csv`, `results/tableS5.csv` | Supplementary Tables S4a, S4b, S5 |
| `results/summary.txt` | every other number quoted in Section 3 and Supplementary Sections S3–S5 |

### Biomedical data (Section 4, Tables 3–5, Figures 3–8; Supplementary Section S6, Figure S3)

```bash
cd realdata
python analysis.py         # Paths 1 and 2, comparison methods -> results/paths_<tag>.json, table3-5.csv
python null_reference.py   # no-cluster references              -> results/null_<tag>.csv
python figures.py          # Figures 3-7                        -> figures/fig_<tag>.png
python figure8_brca.py     # Figure 8
python figures_supp.py     # Supplementary Figure S3
python outcomes.py         # Section 4.6 and S6: outcomes       -> results/outcomes.txt
python brca_sensitivity.py # Section S6: genes and PCs           -> results/brca_sensitivity.csv
```

The processed data are in `realdata/data/`; `prepare_data.py` rebuilds them from the public sources (body dimensions:
R package openintro; DNA methylation: datamicroarray collection; diabetes: scikit-learn; dermatology and HCV: UCI
Machine Learning Repository; breast cancer: TCGA-BRCA from the GDC hub of UCSC Xena), and its docstring describes
every processing step. The results of the paper are included in `realdata/results/`, so the figure scripts can be run
without repeating the analysis.

| Figure / table | Data set | Script |
|---|---|---|
| Table 3, 4, 5 | all | `analysis.py` |
| Figure 3 | Body dimensions | `figures.py` |
| Figure 4 | DNA methylation | `figures.py` |
| Figure 5 | Dermatology | `figures.py` |
| Figure 6 | HCV | `figures.py` |
| Figure 7 | Diabetes | `figures.py` |
| Figure 8 | Breast cancer | `figure8_brca.py` |
| Figure S3 | Diabetes and breast cancer | `figures_supp.py` |

## License

MIT (see `LICENSE`). The data sets are distributed under the licenses of their sources (UCI data: CC BY 4.0; TCGA:
open access).
