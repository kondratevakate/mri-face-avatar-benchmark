"""Checks of the two solvers behind src/pob_drift.py on synthetic data."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pob_drift import angle_deg, fit_offsets, rigid_from  # noqa: E402


def test_rigid_from_recovers_motion():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(200, 3)) * 50
    a = np.radians(3.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = np.array([1.0, -2.0, 0.5])
    R_hat, t_hat = rigid_from(P, P @ R.T + t)
    assert np.allclose(R_hat, R) and np.allclose(t_hat, t)
    assert abs(angle_deg(R_hat) - 3.0) < 1e-6


def test_fit_offsets_recovers_drift_and_atypical_first_scan():
    n = 6
    pairs = list(itertools.combinations(range(n), 2))
    for truth in ([0, 0.5, 0.9, 1.2, 1.5, 1.5], [0, 1.4, 1.4, 1.4, 1.4, 1.4]):
        L, rms = fit_offsets(pairs, [truth[j] - truth[i] for i, j in pairs], n)
        assert np.allclose(L, truth) and rms < 1e-9
