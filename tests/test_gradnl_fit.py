import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import gradnl_fit as gf  # noqa: E402


def _synthetic(field, n_skull=140, n_fb=30, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n_skull, 3))
    skull = 85 * d / np.linalg.norm(d, axis=1, keepdims=True) + [0, 20, 0]
    fb = np.c_[rng.uniform(-45, 45, n_fb), rng.uniform(-40, 0, n_fb), rng.uniform(60, 85, n_fb)]
    x = np.vstack([skull, fb])
    u = field(x) + rng.normal(scale=noise, size=x.shape)
    cls = np.r_[np.full(n_skull, 1), np.full(n_fb, 2)]
    T = np.r_[np.eye(3).ravel(), np.zeros(3), np.zeros(3)]
    return {"ok": np.ones(len(x), bool), "cls": cls, "x_ses": x, "u": u, "transform": T}


def test_fit_config_must_be_explicit():
    with pytest.raises(ValueError):
        gf.get_fit_config("")
    with pytest.raises(KeyError):
        gf.get_fit_config("gf_v0")


def test_selection_keeps_rigid_without_signal():
    tr, rec = gf.fit_session(_synthetic(lambda x: np.zeros_like(x)), gf.get_fit_config("gf_v1"))
    assert rec["chosen"] == "rigid"


def test_selection_finds_scale_and_quadratic():
    cfg = gf.get_fit_config("gf_v1")
    _, rec = gf.fit_session(_synthetic(lambda x: 0.008 * x), cfg)
    assert rec["chosen"] == "affine" and abs(rec["scale_pct_at_origin"] - 0.8) < 0.05
    quad = lambda x: np.c_[3e-4 * x[:, 0] * x[:, 2], 2e-4 * x[:, 1] ** 2, 3e-4 * x[:, 2] ** 2]  # noqa: E731
    _, rec = gf.fit_session(_synthetic(quad), cfg)
    assert rec["chosen"] in ("poly2", "poly3") and rec["face_bone_after_mm"] < 0.15


def test_apply_and_inverse_roundtrip():
    cfg = gf.get_fit_config("gf_v1")
    z = _synthetic(lambda x: 0.006 * x + 1e-4 * x ** 2)
    a = np.deg2rad(3.0)
    M = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    z["transform"] = np.r_[M.ravel(), [1.0, -2.0, 0.5], [0.0, 10.0, 0.0]]
    tr, _ = gf.fit_session(z, cfg)
    p = np.random.default_rng(3).uniform(-90, 90, (50, 3))
    x = gf.apply_ref_to_session(tr, p)
    assert np.abs(gf.apply_session_to_ref(tr, x) - p).max() < 1e-3
    assert np.allclose(gf.rigid_inverse(z["transform"], gf.rigid_apply(z["transform"], p)), p)
