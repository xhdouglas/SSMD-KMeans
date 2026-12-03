"""SSMD k-means: discovering separable subgroups and their number.

    from ssmdkmeans import ssmd_report, load_example
    rep = ssmd_report(X, groups=y, name="My data")          # figure + tables in ./ssmd_report

Lower-level functions: ssmd_kmeans, ssmd_path, pairwise_ssmd, null_reference, known_group_separation.

Reference: Zhang, X. D. SSMD k-Means: Discovering Separable Subgroups and Their Number in Precision Medicine.
Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
from .api import ssmd_kmeans, ssmd_path, pairwise_ssmd, null_reference
from .report import ssmd_report, SSMDReport, known_group_separation
from .data import load_example
from . import core

__version__ = "1.1.0"
__author__ = "Xiaohua Douglas Zhang"
__date__ = "2026-12-01"
