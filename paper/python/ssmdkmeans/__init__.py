"""SSMD k-means: discovering separable subgroups and their number.

    from ssmdkmeans import ssmd_kmeans, ssmd_path, pairwise_ssmd, null_reference
"""
from .api import ssmd_kmeans, ssmd_path, pairwise_ssmd, null_reference
from . import core, rules

__version__ = "1.0.0"
