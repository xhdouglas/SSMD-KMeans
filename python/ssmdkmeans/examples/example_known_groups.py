"""Data with known groups (figure like Figures 4 and 5 of the paper): the dermatology data.

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
from ssmdkmeans import ssmd_report, load_example

X, groups = load_example("dermatology")          # five principal components, six known diseases
rep = ssmd_report(
    X, groups, name="Dermatology",
    short_names=["Pso", "SD", "LP", "PR", "CD", "PRP"],   # labels used in the figure
    pca_standardize=False,                        # the variables are already principal components (panel A only)
    B=60, n_jobs=-1,                              # no-cluster reference: 60 simulated data sets, all cores
    outdir="report_dermatology")
print(rep.tables["path2"])
print(rep.tables["crosstab_path2"])
