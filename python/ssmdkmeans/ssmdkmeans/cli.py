"""Command line: ssmdkmeans-report data.csv [--groups COLUMN] [options]

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import argparse
import pandas as pd
from .report import ssmd_report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ssmdkmeans-report",
                                 description="SSMD k-means report: figure and tables for a data set (CSV, one row per observation).")
    ap.add_argument("csv", help="CSV file; numeric columns are the variables used to form the subgroups")
    ap.add_argument("--groups", help="column with the known groups (omit if there are none)")
    ap.add_argument("--id", help="identifier column (excluded from the analysis)")
    ap.add_argument("--columns", nargs="+", help="variables to use (default: all numeric columns)")
    ap.add_argument("--external", nargs="+", help="variables NOT used in forming the subgroups, shown by subgroup")
    ap.add_argument("--name", default=None, help="name of the data set (default: file name)")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--c", type=float, default=3.0, help="SSMD threshold of Path 2 (default 3)")
    ap.add_argument("--kpreset", type=int, default=None, help="K preset for Path 1 (default: number of known groups)")
    ap.add_argument("--ninit", type=int, default=30, help="starts per coordinate system (default 30, i.e. 120 starts)")
    ap.add_argument("--B", type=int, default=60, help="no-cluster reference data sets (0 to skip; default 60)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel jobs for the reference (-1: all cores)")
    ap.add_argument("--pca", type=int, default=None, help="use the first PCA principal components (standardized data)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="ssmd_report", help="output folder")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv)
    if a.id:
        df = df.drop(columns=a.id)
    groups = df.pop(a.groups) if a.groups else None
    ext = df[a.external] if a.external else None
    if a.external:
        df = df.drop(columns=a.external)
    X = df[a.columns] if a.columns else df.select_dtypes("number")
    name = a.name or a.csv.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    ssmd_report(X, groups, name=name, K_max=a.kmax, c=a.c, K_preset=a.kpreset, n_init=a.ninit, B=a.B, n_jobs=a.jobs,
                pca=a.pca, external=ext, seed=a.seed, outdir=a.out)


if __name__ == "__main__":
    main()
