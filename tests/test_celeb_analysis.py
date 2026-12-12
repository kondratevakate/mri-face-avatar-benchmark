"""Unit checks for the celebrity photo-arm analysis helpers (no real photos)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from celeb_analysis import procrustes2d_matrix, per_identity_ols, dist_rows, bfm_head_frame  # noqa: E402
from celeb_cpu_jobs import perturb  # noqa: E402


def test_procrustes2d_ignores_similarity_and_sees_shape():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(478, 2)) * 50
    th = 0.4
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    moved = 1.7 * base @ Rm.T + np.array([30.0, -12.0])
    other = base + rng.normal(size=base.shape) * 5
    L = np.zeros((3, 478, 3), np.float32)
    L[0, :, :2], L[1, :, :2], L[2, :, :2] = base, moved, other
    D = procrustes2d_matrix(L, np.arange(3))
    assert D[0, 1] < 1e-4
    assert D[0, 2] > 100 * max(D[0, 1], 1e-6)
    assert np.allclose(D, D.T)


def test_per_identity_ols_recovers_slope_and_skips_nan():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 30))

    def f(w):
        y = 0.5 + 2.0 * x[w] + rng.normal(size=30) * 1e-3
        y[0] = np.nan
        return y, np.c_[np.ones(30), x[w]]
    co = per_identity_ols(f, [0, 1, 2])
    assert np.allclose(co[:, 1], 2.0, atol=1e-2) and np.allclose(co[:, 0], 0.5, atol=1e-2)


def test_dist_rows_is_mean_vertex_norm():
    R = np.zeros((2, 5, 3), np.float32)
    R[1, :, 0] = 3.0
    R[1, :, 1] = 4.0
    assert np.allclose(dist_rows(R, [0], [0, 1]), [[0.0, 5.0]])


def test_head_frame_origin_between_eyes_and_mouth():
    u = np.zeros((68, 3))
    u[36:42] = [-30.0, 30.0, 0.0]
    u[42:48] = [30.0, 30.0, 0.0]
    u[48:68] = [0.0, -30.0, 0.0]
    h = bfm_head_frame(u, np.arange(68))
    assert np.allclose(h[42], [30.0, 30.0, 0.0]) and np.allclose(h[48], [0.0, -30.0, 0.0])


def test_perturbations_keep_or_change_size_as_stated():
    img = (np.arange(200 * 160 * 3) % 255).astype(np.uint8).reshape(200, 160, 3)
    assert np.array_equal(perturb(img, "mirror"), img[:, ::-1])
    assert perturb(img, "crop_plus5").shape == (210, 168, 3)
    assert perturb(img, "crop_minus5").shape == (190, 152, 3)
    assert perturb(img, "jpeg75").shape == img.shape
