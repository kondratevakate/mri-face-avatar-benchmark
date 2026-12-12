"""Synthetic checks for the evaluation: similarity recovery, known-camera lift, depth ratio direction."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import evaluate as ev  # noqa: E402
import mrirender as mr  # noqa: E402
from test_mrirender import sphere  # noqa: E402


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    P = rng.normal(0, 30, (200, 3))
    Q = 1.07 * P @ rot(0.3).T + [5, -2, 9]
    s, Rm, tr = ev.umeyama(P, Q)
    assert abs(s - 1.07) < 1e-9 and np.allclose(Rm, rot(0.3)) and np.allclose(tr, [5, -2, 9])


def test_lift_known_camera_inverts_weak_perspective_at_face_depth():
    # points on a fronto-parallel plane through the face origin: weak perspective is exact there
    R, t = mr.look_at([0, 0, 500.0], [0, 0, 0], [0, 1.0, 0])
    f, size = 700.0, 512
    P = np.c_[np.random.default_rng(1).uniform(-40, 40, (100, 2)), np.zeros(100)]
    uvz = mr.project(P, R, t, f, (size / 2, size / 2))
    V = np.c_[uvz[:, :2], np.zeros(100)]  # image-space vertices, flat in depth
    assert np.allclose(ev.lift_known_camera(V, R, t, f, size, np.zeros(3)), P, atol=1e-9)


def test_lift_scales_depth_toward_viewer():
    # a point 10 px "toward the viewer" in 3DDFA units must come out closer to the camera by 10 * Z0 / f mm
    R, t = mr.look_at([0, 0, 500.0], [0, 0, 0], [0, 1.0, 0])
    V = np.array([[256.0, 256.0, 0.0], [256.0, 256.0, 10.0]])
    P = ev.lift_known_camera(V, R, t, 700.0, 512, np.zeros(3))
    assert np.isclose(P[1, 2] - P[0, 2], 10 * 500 / 700)  # camera sits at +z, so closer = larger z


def test_depth_ratio_flags_a_flattened_face():
    v, f = sphere(r=60, n=60)
    f = mr.orient_outward(v, f)
    tgt = ev.Target(v, f)
    axis = np.array([0, 0, -1.0])  # camera looks along -z
    cap = v[v[:, 2] > 20]
    c = cap.mean(0)
    flat = c + (cap - c) + (0.7 - 1) * np.outer((cap - c) @ axis, axis)
    assert abs(ev.depth_scale(flat, axis, tgt) - 0.7) < 0.08
    assert abs(ev.depth_scale(cap, axis, tgt) - 1.0) < 0.03


def test_icp_scale_is_bounded():
    """Regression: an unbounded similarity ICP inflated poor predictions by +97..+165 %. A cloud that is 3x too
    small must stay inside the size bounds and report that the bound was hit."""
    from evaluate import SCALE_BOUNDS, Target, similarity_icp
    rng = np.random.default_rng(1)
    u = rng.normal(size=(4000, 3))
    v = 80 * u / np.linalg.norm(u, axis=1, keepdims=True)
    from scipy.spatial import ConvexHull
    tgt = Target(v, ConvexHull(v).simplices)
    _, s, hit = similarity_icp(v[:1500] / 3.0, tgt)
    assert hit and SCALE_BOUNDS[0] <= s <= SCALE_BOUNDS[1]  # a too-small sphere inside a sphere has no unique
    # fit once the bound stops the scale, so only the bound and the flag are checked
    _, s, hit = similarity_icp(v[:1500] * 1.1, tgt)
    assert not hit and abs(s - 1 / 1.1) < 0.02


def test_metric_camera_lift_is_inverse_of_projection_frame():
    """Level A: a mesh given in OpenCV camera mm must land back on its world position with the true camera."""
    from evaluate import lift_metric_camera
    from mrirender import look_at
    rng = np.random.default_rng(3)
    Pw = rng.normal(size=(100, 3)) * 50
    R, t = look_at(np.array([300.0, 50.0, 400.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
    Pc = Pw @ R.T + t
    assert np.allclose(lift_metric_camera(Pc, R, t), Pw, atol=1e-9)


def test_pred_contract_flags_units_and_missing_fields(tmp_path):
    from pred_contract import check_view
    rng = np.random.default_rng(0)
    V = np.c_[rng.uniform(150, 350, (500, 2)), rng.uniform(0, 60, 500)].astype(np.float32)
    good = tmp_path / "good.npz"
    np.savez(good, status="ok", V=V, V_cam_mm=np.c_[V[:, :2] - 256, V[:, 2] + 500].astype(np.float32),
             method="x", method_version="1")
    assert check_view(good, 512) == []
    metres = tmp_path / "m.npz"
    np.savez(metres, status="ok", V=V, V_cam_mm=(np.c_[V[:, :2] - 256, V[:, 2] + 500] / 1000).astype(np.float32),
             method="x", method_version="1")
    assert any("metres" in e for e in check_view(metres, 512))
    bad = tmp_path / "b.npz"
    np.savez(bad, status="ok", V=V)
    assert "missing method" in check_view(bad, 512)


def _grid_face():
    """Flat MRI 'skin' of 1 mm spacing; the left half (x < 0) is the mask, split into two regions."""
    xs, ys = np.meshgrid(np.arange(-40, 40.0), np.arange(-20, 20.0))
    v = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    face = v[:, 0] < 0
    regs = {"a": face & (v[:, 1] < 0), "b": face & (v[:, 1] >= 0)}
    return v, face, regs


def test_face_metrics_ignore_points_outside_mask():
    # extra predicted points far outside the mask (a FLAME scalp/neck) must not change masked accuracy
    v, face, regs = _grid_face()
    seen = np.ones(len(v), bool)
    tree = ev.cKDTree(v)
    P = v[face] + [0, 0, 0.5]
    extra = v[~face] + [0, 0, 5.0]
    for Q in (P, np.r_[P, extra]):
        _, j = tree.query(Q)
        d = Q[:, 2].copy()
        m = ev.face_metrics(d, j, Q, seen, face, regs, v)
        assert abs(m["median_abs"] - 0.5) < 1e-9
        assert m["completeness_frac_within"] == 1.0


def test_face_metrics_penalise_partial_coverage():
    # a method returning only region "a" is accurate there but covers only half of the mask
    v, face, regs = _grid_face()
    seen = np.ones(len(v), bool)
    Q = v[regs["a"]]
    _, j = ev.cKDTree(v).query(Q)
    m = ev.face_metrics(np.zeros(len(Q)), j, Q, seen, face, regs, v)
    assert m["median_abs"] == 0.0
    assert 0.4 < m["completeness_frac_within"] < 0.6
    assert m["regions_median_abs"]["b"] is None


def test_face_metrics_keep_the_sign_per_region():
    # region a lies 1 mm inside the skin, region b 2 mm outside: |d| alone cannot tell the two apart
    v, face, regs = _grid_face()
    seen = np.ones(len(v), bool)
    Q = v[face]
    _, j = ev.cKDTree(v).query(Q)
    d = np.where(regs["a"][j], -1.0, 2.0)
    m = ev.face_metrics(d, j, Q, seen, face, regs, v)
    assert m["regions_median_signed"] == {"a": -1.0, "b": 2.0}
    assert m["regions_median_abs"] == {"a": 1.0, "b": 2.0}


def test_render_view_subset_keeps_grid_cameras():
    import render_grid as rg
    full = rg.select_views(None)
    sub = rg.select_views(r"^grid_y[+-]0[03]0_p[+-](00|15)_")
    assert len(full) == 50 and len(sub) == 9
    assert all(v in full for v in sub)
    import pytest
    with pytest.raises(SystemExit):
        rg.select_views("no_such_view")


def test_eval_views_filter_is_a_recorded_status(tmp_path, monkeypatch):
    """EVAL_VIEWS (budget subset) marks the other views not_run_filtered, distinct from not_run and from failures."""
    import json as _json
    v = np.random.default_rng(0).normal(size=(40, 3))
    np.savez(tmp_path / "mesh.npz", v_world=v, faces=np.array([[0, 1, 2]]), o=np.zeros(3), H=np.eye(3))
    views = [{"name": n, "kind": "grid", "yaw": 0, "pitch": 0, "f_equiv_mm": 50}
             for n in ("grid_y+000_p+00_f050", "grid_y+030_p+00_f050")]
    _json.dump({"views": views}, open(tmp_path / "meta.json", "w"))
    monkeypatch.setattr(ev, "face_mask", lambda vv, o, H: (np.ones(len(vv), bool), {}))
    monkeypatch.setenv("EVAL_VIEWS", r"y\+000_p\+00")
    rows = ev.evaluate_scan(str(tmp_path), "ext:deca")
    assert [r["status"] for r in rows] == ["not_run", "not_run_filtered"]
