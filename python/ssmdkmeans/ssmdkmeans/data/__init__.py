"""Example data sets used in the paper (Section 4).

* "dermatology": 366 patients, the first five principal components of the 34 standardized clinical and
  histopathological features (the 8 missing ages replaced by the median age), six known diseases.  Source: UCI
  Machine Learning Repository, https://archive.ics.uci.edu/dataset/33/dermatology, licensed under CC BY 4.0
  (original owners N. Ilter and H. A. Guvenir); Guvenir, H. A., Demiroz, G. and Ilter, N. (1998). Learning
  differential diagnosis of erythemato-squamous diseases using voting feature intervals. Artificial Intelligence in
  Medicine, 13, 147-165.
* "diabetes": 442 patients, seven of the ten baseline variables (age, BMI, mean arterial pressure, total cholesterol,
  HDL, log triglycerides, glucose), no known groups.  Source: Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R.
  (2004). Least angle regression. The Annals of Statistics, 32(2), 407-499, doi:10.1214/009053604000000067.

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import os
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_example(name):
    """Return (X, groups): X a DataFrame of the analysed variables, groups a Series of known groups or None."""
    files = {"dermatology": "dermatology.csv", "diabetes": "diabetes.csv"}
    if name not in files:
        raise ValueError(f"unknown example {name!r}; choose from {sorted(files)}")
    df = pd.read_csv(os.path.join(_HERE, files[name]))
    lab = df.pop("label")
    if name == "diabetes":
        return df, None
    order = ["psoriasis", "seb. dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pit. rubra pilaris"]
    return df, pd.Series(pd.Categorical(lab, categories=order), name="disease")
