"""Tests for the Case A median-map figure helpers (tools/case_a_median_maps.py) on synthetic arrays."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import case_a_median_maps as cm  # noqa: E402


def test_median_over_photos_needs_min_photos():
    nan = np.nan
    stack = np.array([[1.0, 1.0, nan, 5.0],
                      [2.0, nan, nan, 5.0],
                      [3.0, 3.0, nan, nan],
                      [9.0, nan, 4.0, nan]])
    out, n = cm.median_over_photos(stack)
    assert n.tolist() == [4, 2, 1, 2]
    assert out[0] == 2.5  # median of 1, 2, 3, 9
    assert np.isnan(out[1:]).all()  # fewer than MIN_PHOTOS (3) photos give a value


def test_transfer_takes_nearest_vertex_that_has_a_value():
    x = np.array([np.nan, 7.0, 8.0])
    j = np.array([[0, 1, 2],     # nearest has no value -> next one with a value
                  [2, 1, -1],    # nearest has a value
                  [-1, -1, -1],  # no skin vertex within TRANSFER_MM
                  [0, -1, -1]])  # only a vertex without value
    out = cm.transfer_values(x, j)
    assert out[0] == 7.0 and out[1] == 8.0
    assert np.isnan(out[2]) and np.isnan(out[3])


def test_spread_is_weighted_mean_of_nearby_signed_distances():
    class Flat:  # signed distance = z, nearest vertex = index of the closest x-y grid vertex
        def __init__(self, v):
            self.v = v

        def signed(self, p):
            d = ((p[:, None, :2] - self.v[None, :, :2]) ** 2).sum(-1)
            return p[:, 2], d.argmin(1)
    from scipy.spatial import cKDTree
    v = np.c_[np.arange(5) * 50.0, np.zeros(5), np.zeros(5)]  # vertices far apart: each sees only its own point
    display = np.ones(5, bool)
    display[4] = False
    idx = np.nonzero(display)[0]
    P = np.c_[v[:4, :2], [1.0, -2.0, 0.5, 3.0]]
    val = cm.spread(P, Flat(v), display, idx, cKDTree(v[idx]))
    assert np.allclose(val[:4], [1.0, -2.0, 0.5, 3.0], atol=1e-6)
    assert np.isnan(val[4])  # not a display vertex
