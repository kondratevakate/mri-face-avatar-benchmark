"""Unit checks for the label-noise helpers of the celebrity photo arm (synthetic data only)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from celeb_label_checks import similarity_2d, anisotropy, loo_median_score, ID_AUTO  # noqa: E402


def test_similarity_2d_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(5, 2)) * 20
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = 1.4 * src @ R.T + np.array([5.0, -3.0])
    T = similarity_2d(src, dst)
    assert np.allclose(src @ T[:, :2].T + T[:, 2], dst, atol=1e-8)


def test_anisotropy_is_one_for_similarity_and_sees_stretch():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(50, 2))
    assert abs(anisotropy(ref, 2.0 * ref[:, ::-1] + 3.0) - 1.0) < 1e-8
    assert abs(anisotropy(ref, ref * np.array([1.3, 1.0])) - 1.3) < 1e-8


def test_identity_score_flags_the_impostor_and_not_the_others():
    """Nine photos of one person plus one of another: only the impostor scores below the exclusion threshold,
    and it does not pull the others down (the reference is a median)."""
    rng = np.random.default_rng(2)
    person, other = rng.normal(size=512), rng.normal(size=512)
    E = np.array([person + 0.6 * rng.normal(size=512) for _ in range(9)] + [other + 0.6 * rng.normal(size=512)])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    s = loo_median_score(E @ E.T)
    assert s[9] < ID_AUTO and np.all(s[:9] > ID_AUTO)
