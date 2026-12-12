"""ageing_delta jaw step: blend weight, relative pose and NaN-aware blending."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ageing_delta as ad  # noqa: E402


def test_weight_is_smooth_and_monotone():
    y = np.linspace(-90, 40, 131)
    h = np.c_[np.zeros_like(y), y, np.zeros_like(y)]
    w = ad.jaw_weight(h)
    assert w[0] > 0.98 and w[-1] < 0.01            # chin -> jaw, mouth and above -> cranium
    assert np.all(np.diff(w) <= 0)                  # monotone, no seam
    assert np.max(np.abs(np.diff(w))) < 0.06        # no step: at most ~5% per mm


def test_relative_pose_angle_and_shift():
    a = np.radians(10.0)
    Rc = np.eye(3)
    Rj = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ang, shift = ad.relative_pose(Rc, (0, 0, 0), Rj, (0, 3, 4))
    assert abs(ang - 10.0) < 1e-6 and abs(np.linalg.norm(shift) - 5.0) < 1e-9


def test_blend_uses_dominant_side_when_other_is_nan():
    d_c = np.array([1.0, np.nan, 1.0, np.nan], np.float32)
    d_j = np.array([np.nan, 2.0, 3.0, 2.0], np.float32)
    w = np.array([0.0, 1.0, 0.5, 0.5], np.float32)
    out = ad.blend(d_c, d_j, w)
    assert out[0] == 1.0 and out[1] == 2.0 and out[2] == 2.0 and np.isnan(out[3])


def test_ellipsoid_contains_chin_not_forehead():
    h = np.array([[0.0, -65.0, -55.0], [0.0, 60.0, 0.0]])
    assert ad.in_jaw_ellipsoid(h).tolist() == [True, False]


def test_as_euler_unwraps_registration_output():
    sitk = __import__("SimpleITK")
    e = sitk.Euler3DTransform((1.0, 2.0, 3.0), 0.1, 0.0, 0.0, (4.0, 5.0, 6.0))
    out = ad.as_euler(sitk.CompositeTransform([e]))
    assert np.allclose(np.reshape(out.GetMatrix(), (3, 3)), np.reshape(e.GetMatrix(), (3, 3)))
    assert np.allclose(out.GetParameters(), e.GetParameters())


def test_recenter_keeps_the_mapping():
    sitk = __import__("SimpleITK")
    e = sitk.Euler3DTransform((10.0, -20.0, 5.0), 0.1, -0.05, 0.2, (3.0, 4.0, -2.0))
    r = ad.recenter(e, (0.0, -80.0, -40.0))
    for p in [(0.0, 0.0, 0.0), (50.0, -60.0, 30.0), (-20.0, 10.0, 90.0)]:
        assert np.allclose(e.TransformPoint(p), r.TransformPoint(p), atol=1e-9)
    assert np.allclose(r.GetCenter(), (0.0, -80.0, -40.0))


def test_head_frame_matches_render_grid_convention():
    """render_grid stores v_head = (v - o) @ H.T with head axes as ROWS of H; an asymmetric H catches a transpose."""
    rng = np.random.default_rng(0)
    H, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert not np.allclose(H, H.T)
    o = np.array([1.0, 2.0, 3.0])
    v = rng.normal(size=(5, 3)) * 50
    assert np.allclose(ad.to_head(v, o, H), (v - o) @ H.T)
    assert np.allclose(ad.from_head(ad.to_head(v, o, H), o, H), v)


def test_session_list_requires_existing_t1(tmp_path):
    import pytest
    t1 = tmp_path / "a_T1w.nii.gz"
    t1.write_bytes(b"x")
    ok = tmp_path / "ok.csv"
    ok.write_text(f"label,t1,epoch,model\nses-a,{t1},2012,Skyra\n")
    assert ad.read_session_list(str(ok))[0]["label"] == "ses-a"
    bad = tmp_path / "bad.csv"
    bad.write_text(f"label,t1,epoch,model\nses-b,{tmp_path / 'missing.nii.gz'},,\n")
    with pytest.raises(FileNotFoundError):
        ad.read_session_list(str(bad))


def test_fov_edge_distance():
    sitk = __import__("SimpleITK")
    img = sitk.Image(10, 20, 30, sitk.sitkFloat32)
    img.SetSpacing((1.0, 2.0, 0.5))
    img.SetOrigin((5.0, -3.0, 2.0))
    pts = np.array([[5.0 + 4.5, -3.0 + 19.0, 2.0 + 7.25],   # centre-ish: min(4.5, 4.5 | 19, 19 | 7.25, 7.25)
                    [5.0, -3.0 + 10.0, 2.0 + 5.0],          # on the x=0 face
                    [3.0, 0.0, 5.0]])                       # outside in x
    d = ad.fov_edge_distance_mm(img, pts)
    assert abs(d[0] - 4.5) < 1e-9 and abs(d[1]) < 1e-9 and d[2] < 0


def test_alignment_failed_treats_nan_scalp_residual_as_failure():
    """Row 4 (2026-11-24): vertex NaN, occiput 12.4 mm passed as ok because max(nan, 12.4) is nan."""
    assert ad.alignment_failed({"vertex": float("nan"), "occiput": 12.4})
    assert ad.alignment_failed({"vertex": float("nan"), "occiput": 0.5})
    assert ad.alignment_failed({"vertex": 0.5, "occiput": 2.5})
    assert not ad.alignment_failed({"vertex": 0.5, "occiput": 0.8})
