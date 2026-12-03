"""Basic tests of ssmdkmeans (run with pytest).  Author: Xiaohua Douglas Zhang.  Date: December 1, 2026."""
import os
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
from sklearn.metrics import adjusted_rand_score
import ssmdkmeans as sk


@pytest.fixture(scope="module")
def two_groups():
    rng = np.random.default_rng(123)
    X = np.vstack([rng.standard_normal((150, 2)), rng.standard_normal((150, 2)) + 4])
    return X, np.repeat([0, 1], 150)


def test_recovers_two_separated_groups(two_groups):
    X, truth = two_groups
    lab, J = sk.ssmd_kmeans(X, 2, n_init=3)
    assert J > 3 and adjusted_rand_score(truth, lab) > 0.95


def test_global_random_state_unchanged(two_groups):
    X, _ = two_groups
    np.random.seed(1); a = np.random.rand()
    np.random.seed(1); sk.ssmd_kmeans(X, 2, n_init=1); b = np.random.rand()
    assert a == b


def test_affine_invariance(two_groups):
    X, _ = two_groups
    lab, J = sk.ssmd_kmeans(X, 2, n_init=3)
    lab2, J2 = sk.ssmd_kmeans(X @ np.array([[2, 0.5], [1, 3]]) + 10, 2, n_init=3)
    assert adjusted_rand_score(lab, lab2) == 1 and abs(J - J2) < 1e-6


def test_no_subgroups_in_one_population():
    Z = np.random.default_rng(7).standard_normal((200, 2))
    assert sk.ssmd_path(Z, K_max=3, n_init=2)["K_hat"] == 1


def test_pairwise_ssmd_matches_J(two_groups):
    X, _ = two_groups
    lab, J = sk.ssmd_kmeans(X, 2, n_init=3)
    M = sk.pairwise_ssmd(X, lab)
    assert abs(M[0, 1] - J) < 1e-8


def test_report_writes_only_when_asked(tmp_path):
    X, g = sk.load_example("dermatology")
    r = sk.ssmd_report(X, g, K_max=6, n_init=2, B=0, pca_standardize=False, verbose=False)
    assert r.files == [] and r.figure is not None
    out = tmp_path / "rep"
    r = sk.ssmd_report(X, g, K_max=6, n_init=2, B=2, pca_standardize=False, outdir=str(out), formats=("png",),
                       dpi=50, excel=False, verbose=False)
    assert r.K_preset == 6 and all(os.path.exists(f) for f in r.files)
    assert {"summary", "known_groups", "J_path", "path1", "path2", "assignments"} <= set(r.tables)


def test_report_without_known_groups():
    X, _ = sk.load_example("diabetes")
    r = sk.ssmd_report(X, K_max=4, K_preset=3, n_init=2, B=0, verbose=False)
    assert r.groups is None and "path1" in r.tables and r.figure is not None
