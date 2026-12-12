import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import gradnl_patches as gp  # noqa: E402


def test_config_must_be_explicit():
    with pytest.raises(ValueError):
        gp.get_config("")
    with pytest.raises(KeyError):
        gp.get_config("gp_v0")
    assert gp.get_config("gp_v1")["name"] == "gp_v1"


def test_grid_points_lattice_and_cap():
    m = np.ones((30, 30, 30), bool)
    pts = gp.grid_points(m, np.array([10.0, 10.0, 10.0]), 1000)
    assert len(pts) == 27 and np.all(pts % 10 == 5)
    assert len(gp.grid_points(m, np.array([10.0, 10.0, 10.0]), 5)) == 5


def test_cell_points_cover_thin_shell():
    """Regression (gp_v1 QC): a lattice misses a thin layer; cells keep one point per occupied cell."""
    m = np.zeros((60, 60, 60), bool)
    m[:, :, 31:33] = True  # 2-voxel sheet off the lattice phase
    assert len(gp.grid_points(m, np.array([14.0, 14.0, 14.0]), 1000)) == 0
    pts = gp.cell_points(m, np.ones(3), 14.0, 1000)
    assert len(pts) == 25 and m[tuple(pts.T)].all()


def test_affine_fit_recovers_scale():
    import gradnl_qc as q
    rng = np.random.default_rng(1)
    p = rng.uniform(-90, 90, (200, 3))
    A0 = np.eye(3) * 0.008
    u = p @ A0.T + np.array([0.3, -0.2, 0.1])
    A, b, r = q.affine_fit(p, u)
    assert np.allclose(A, A0, atol=1e-9) and np.abs(r).max() < 1e-9
    assert abs(100 * np.trace(A) / 3 - 0.8) < 1e-6


def test_patch_shift_recovers_known_translation():
    """A smooth blob volume shifted by a known amount: the patch translation must recover it (sign convention
    p -> T(p + u))."""
    import SimpleITK as sitk
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(rng.random((48, 48, 48)).astype(np.float32), 2.0)
    ref = sitk.GetImageFromArray(a)
    shift = np.array([1.5, -0.8, 1.0])  # x, y, z (mm, LPS == index axes here)
    b = ndi.shift(a, shift[::-1], order=3, mode="nearest")  # content moves by +shift
    mov = sitk.GetImageFromArray(b.astype(np.float32))
    cfg = gp.get_config("gp_v1")
    u, mi, it = gp.patch_shift(ref, mov, sitk.Euler3DTransform(), np.array([24, 24, 24]), cfg)
    assert np.allclose(u, shift, atol=0.25), u


def test_patch_shift_tissue_region_and_tiny_mask():
    """gp_v5: the patch metric is restricted to a tissue region; a region that leaves almost no voxels must raise
    (recorded as a failed patch), never silently fall back to the full sphere."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    rng = np.random.default_rng(2)
    a = ndi.gaussian_filter(rng.random((48, 48, 48)).astype(np.float32), 2.0)
    shift = np.array([-1.2, 0.7, 0.9])
    b = ndi.shift(a, shift[::-1], order=3, mode="nearest")
    ref, mov = sitk.GetImageFromArray(a), sitk.GetImageFromArray(b.astype(np.float32))
    cfg = gp.get_config("gp_v5")
    region = np.zeros(a.shape, bool)
    region[:, :, 24:] = True  # half of the sphere
    u, _, _ = gp.patch_shift(ref, mov, sitk.Euler3DTransform(), np.array([24, 24, 24]), cfg, region)
    assert np.allclose(u, shift, atol=0.3), u
    tiny = np.zeros(a.shape, bool)
    tiny[24, 24, 24:27] = True
    with pytest.raises(RuntimeError):
        gp.patch_shift(ref, mov, sitk.Euler3DTransform(), np.array([24, 24, 24]), cfg, tiny)


def test_v5_requires_external_brain_mask():
    a = np.zeros((10, 10, 10), np.float32)
    z = np.zeros_like(a)
    with pytest.raises(ValueError):
        gp.tissue_masks_v5(a, np.ones(3), z, z, z, np.zeros(a.shape, bool), None, np.zeros((2, 3)),
                           gp.get_config("gp_v5"))


def test_transform_from_params_roundtrip():
    """Resume (2026-11-08 reboot killed the v5 pilot with no saved patches): the saved rigid transform must rebuild
    the same mapping."""
    import SimpleITK as sitk
    T = sitk.Euler3DTransform()
    T.SetCenter((1.0, -20.0, 5.0))
    T.SetRotation(0.05, -0.03, 0.02)
    T.SetTranslation((2.0, -1.5, 0.7))
    tp = np.r_[T.GetMatrix(), T.GetTranslation(), T.GetCenter()]
    T2 = gp.transform_from_params(tp)
    for p in [(0.0, 0.0, 0.0), (80.0, -40.0, 60.0)]:
        assert np.allclose(T.TransformPoint(p), T2.TransformPoint(p), atol=1e-6)


def test_merge_rows_refuses_mixed_plans(tmp_path):
    import json
    import gradnl_qc as q
    for r, cfgname in ((1, "gp_v5"), (2, "gp_v4")):
        d = tmp_path / f"row_{r}"
        d.mkdir()
        json.dump([{"row": r, "status": "ok"}], open(d / "gradnl.json", "w"))
        np.savez(d / "tissue_ref.npz", config=cfgname, **{f"centres_{c}": np.zeros((2, 3), int) for c in q.CLASSES})
    with pytest.raises(ValueError):
        q.merge_rows(str(tmp_path))
