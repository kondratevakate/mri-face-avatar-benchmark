"""Coordinate mappings of the GPU runners, checked without the models (they need FLAME and a GPU)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))


def test_deca_crop_mapping_round_trip_and_depth_sign():
    """Pixels -> DECA normalised crop space (y down after DECA's flip, z negated) -> back to pixels."""
    from run_deca import RES, crop_tform, crop_to_image
    rng = np.random.default_rng(0)
    lm = rng.uniform(180, 330, (68, 2))
    tf = crop_tform(lm)
    P = np.c_[rng.uniform(150, 360, (200, 2)), rng.uniform(-30, 30, 200)]  # px, z toward viewer in px
    uv = np.c_[P[:, :2], np.ones(200)] @ tf.params[:2].T          # crop px
    s = np.sqrt(abs(np.linalg.det(tf.params[:2, :2])))             # crop px per original px
    tv = np.c_[uv / RES * 2 - 1, -P[:, 2] * s / (RES / 2.0)]       # DECA trans_verts convention
    assert np.allclose(crop_to_image(tv, tf.params), P, atol=1e-6)


def test_mica_pnp_places_known_points():
    """PnP with the true intrinsics recovers a known pose; pixel depth is toward the viewer."""
    import cv2
    from common import intrinsics
    from run_mica import place
    rng = np.random.default_rng(1)
    L3 = rng.normal(size=(68, 3)) * [40, 40, 20]
    Rm, _ = cv2.Rodrigues(np.array([0.1, -0.3, 0.05]))
    t = np.array([5.0, -10.0, 450.0])
    K = intrinsics(711.1, 512)
    Pc = L3 @ Rm.T + t
    lm = Pc[:, :2] / Pc[:, 2:3] * K[0, 0] + K[:2, 2]
    Pc2, V = place(L3, L3, lm, K)
    assert np.allclose(Pc2, Pc, atol=1e-3)
    nearest = np.argmin(Pc[:, 2])
    assert V[nearest, 2] == V[:, 2].max()


def test_deca_mean_code_zeroes_only_the_shape():
    import types
    from run_deca import mean_code
    code = {"shape": np.ones((1, 100)), "exp": np.full((1, 50), 2.0), "pose": np.full((1, 6), 3.0)}
    m = mean_code(code, types.SimpleNamespace(zeros_like=np.zeros_like))
    assert not m["shape"].any() and code["shape"].all()  # input untouched
    assert m["exp"] is code["exp"] and m["pose"] is code["pose"]


def test_flame_runners_write_a_mean_face_control():
    # copy_preds turns V_mean into pred_<method>_mean; every FLAME method needs it for H3/H8 (2026-11-09)
    import pathlib
    gpu = pathlib.Path(__file__).resolve().parents[1] / "gpu"
    for m in ("deca", "mica", "smirk", "gagavatar"):
        assert '"V_mean"' in (gpu / f"run_{m}.py").read_text(encoding="utf-8"), m
