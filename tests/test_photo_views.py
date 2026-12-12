"""Case A pieces: the photo -> render similarity is recovered exactly, evaluate maps photo vertices through it, and
thick-slice T1 is resampled to an isotropic grid with a consistent affine."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import evaluate as ev  # noqa: E402
import mrirender as mr  # noqa: E402
import photo_views as pv  # noqa: E402


def _A(s, deg, t):
    c, n = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.c_[s * np.array([[c, -n], [n, c]]), t]


def test_similarity_2d_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(100, 900, (15, 2))
    A = _A(0.47, 8.0, [12.0, -30.0])
    dst = src @ A[:, :2].T + A[:, 2]
    B, s, res = pv.similarity_2d(src, dst)
    assert np.allclose(B, A, atol=1e-9) and abs(s - 0.47) < 1e-9 and res < 1e-9


def test_photo_to_render_maps_xy_and_scales_depth():
    A = _A(0.5, 90.0, [10.0, 20.0])
    V = np.array([[2.0, 0.0, 4.0], [0.0, 2.0, -6.0]])
    W = ev.photo_to_render(V, A)
    assert np.allclose(W[:, :2], [[10.0, 21.0], [9.0, 20.0]])
    assert np.allclose(W[:, 2], [2.0, -3.0])


def test_resample_iso_gives_isotropic_voxels_and_keeps_corners():
    aff = np.diag([6.0, 0.72, 0.72, 1.0])
    aff[:3, 3] = [-70.0, -100.0, -90.0]
    d = np.random.default_rng(1).random((25, 40, 30)).astype(np.float32)
    r, B = mr.resample_iso(d, aff, 1.0)
    vox = np.sqrt((B[:3, :3] ** 2).sum(0))
    assert np.allclose(vox, 1.0, atol=0.05)
    last_old = aff[:3, :3] @ (np.array(d.shape) - 1) + aff[:3, 3]
    last_new = B[:3, :3] @ (np.array(r.shape) - 1) + B[:3, 3]
    assert np.allclose(last_old, last_new) and np.allclose(B[:3, 3], aff[:3, 3])
    assert abs(r[0, 0, 0] - d[0, 0, 0]) < 1e-6 and abs(r[-1, -1, -1] - d[-1, -1, -1]) < 1e-6


def test_every_mesh_config_names_resampling_explicitly():
    assert all("resample_mm" in c for c in mr.MESH_CONFIGS.values())


def test_case_a_summary_leaves_out_unusable_regions():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import case_a_report as cr
    reg = {g: 1.0 for g in cr.USABLE}
    reg.update({g: 50.0 for g in cr.EXCLUDED})
    rows = cr.summary({"m": {"photo_1": {"regions": reg, "icp_scale": 1.0, "scale_bounded": False}}})
    assert rows["m"]["usable_face_mm"] == 1.0 and rows["m"]["regions_median_mm"]["chin"] == 50.0


def test_surface_align_recovers_a_rigid_motion_of_a_scalp():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import surface_align as sa
    rng = np.random.default_rng(2)
    u = rng.normal(size=(4000, 3))
    u[:, 2] = np.abs(u[:, 2])
    scalp = 90.0 * u / np.linalg.norm(u, axis=1, keepdims=True) * np.array([1.0, 1.2, 1.1])  # dome, not a sphere
    brow = np.exp(-((scalp[:, 0] / 25.0) ** 2 + ((scalp[:, 2] - 20.0) / 10.0) ** 2)) * (scalp[:, 1] > 0)
    scalp[:, 1] += 12.0 * brow  # an off-centre ridge (brows) breaks the dome's symmetry, as on a real head
    R, t = sa.rot(8.0, -5.0), np.array([3.0, -6.0, 4.0])
    moved = (scalp - t) @ R  # inverse motion: aligning moved back onto scalp needs R, t
    # a single ICP from identity can stall on a smooth dome (local minimum); align() starts from a pitch/yaw grid
    R1, t1, res, _ = sa.align(moved, scalp, lambda x: x[:, 2] > 20.0)
    assert res < 0.5 and np.allclose(moved @ R1.T + t1, scalp, atol=0.5)
    # self-alignment is the identity (the floor check on real data: a session against itself must give 0 mm)
    R2, t2, res2, _ = sa.align(scalp, scalp, lambda x: x[:, 2] > 20.0)
    assert np.allclose(scalp @ R2.T + t2, scalp, atol=1e-6)


def test_case_a_2018_distance_is_zero_on_the_same_surface_and_nan_far_away():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import case_a_2018 as c18
    v = np.c_[np.random.default_rng(3).uniform(-20, 20, (500, 2)), np.zeros(500)]
    n = np.tile([0.0, 0.0, 1.0], (500, 1))
    d = c18.distances_to(np.r_[v[:5] + [0, 0, 1.5], [[0, 0, 50.0]]], v, n)
    assert np.allclose(d[:5], 1.5) and np.isnan(d[5])
