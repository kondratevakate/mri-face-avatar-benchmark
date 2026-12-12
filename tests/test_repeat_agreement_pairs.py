"""Pair-list version of the T1 repeat agreement (src/repeat_agreement_pairs.py)."""
import os
import sys

import numpy as np
import pytest
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_constants_match_the_simon_script():
    import repeat_agreement_pairs as rap
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "t1_repeat_agreement.py")).read()
    assert 'RIGID, MOBILE = ("forehead", "temples", "nose"), ("periorbital", "lips", "chin")' in src
    assert (rap.RIGID, rap.MOBILE) == (("forehead", "temples", "nose"), ("periorbital", "lips", "chin"))
    assert rap.MESH_CONFIG == "t1_v1" and rap.FRONT_MM == 60.0 and rap.MAX_ABS_MM == 15.0


def test_rigid_icp_removes_a_small_rigid_motion():
    import repeat_agreement_pairs as rap
    rng = np.random.default_rng(0)
    u = rng.normal(size=(6000, 3))
    V = 80.0 * u / np.linalg.norm(u, axis=1, keepdims=True) * np.array([1.0, 1.2, 0.9])  # ellipsoid "head"
    a = np.deg2rad(3.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    P = V @ R.T + np.array([1.5, -2.0, 0.5])
    Q = rap.rigid_icp(P, cKDTree(V), V)
    assert np.median(cKDTree(V).query(Q)[0]) < 0.5


def test_unknown_drop_region_is_an_error():
    import repeat_agreement_pairs as rap
    with pytest.raises(ValueError, match="unknown regions"):
        rap.pair_agreement("a.nii.gz", "b.nii.gz", ref=None, drop=("noze",))
