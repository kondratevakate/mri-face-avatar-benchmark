"""Synthetic checks for the render geometry: camera round trip, outward normals, rasterizer depth, head frame."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import mrirender as mr  # noqa: E402


def sphere(r=50.0, n=40):
    from skimage.measure import marching_cubes
    g = np.linspace(-r * 1.3, r * 1.3, n)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    v, f, _, _ = marching_cubes(np.sqrt(X ** 2 + Y ** 2 + Z ** 2), r)
    v = v * (g[1] - g[0]) + g[0]
    return v, f.astype(np.int32)


def test_project_backproject_round_trip():
    rng = np.random.default_rng(0)
    R, t = mr.look_at([100.0, 50.0, 400.0], [0, 0, 0], [0, 1.0, 0])
    p = rng.normal(0, 30, (50, 3))
    uvz = mr.project(p, R, t, 700.0, (256, 256))
    assert np.allclose(mr.backproject(uvz[:, :2], uvz[:, 2], R, t, 700.0, (256, 256)), p, atol=1e-8)


def test_orient_outward_fixes_inverted_winding():
    # this bug produced near-black renders: marching cubes winding gave inward normals
    v, f = sphere()
    for faces in (f, f[:, ::-1]):
        g = mr.orient_outward(v, faces)
        n = mr.vertex_normals(v, g)
        assert (np.einsum("ij,ij->i", n, v) > 0).mean() > 0.99


def test_raster_depth_matches_sphere_front():
    v, f = sphere()
    f = mr.orient_outward(v, f)
    R, t = mr.look_at([0, 0, 300.0], [0, 0, 0], [0, 1.0, 0])
    img, depth, tri, vis = mr.render(v, f, mr.vertex_normals(v, f), R, t, 150.0, 128)  # sphere fits the frame
    assert abs(depth[64, 64] - 250.0) < 1.5  # front of a r=50 sphere seen from 300 mm
    assert img[64, 64, 0] > 200  # lit, facing the camera
    # seen cap from 300 mm: cos(angle) > 50/300, i.e. 41.7 % of the area; grazing rim is ambiguous
    assert vis[v[:, 2] > 25].mean() > 0.97  # front cap: first version marked a third of it hidden
    assert vis[v[:, 2] < -5].sum() == 0     # back half never seen
    assert 0.28 < vis.mean() < 0.45


def test_head_frame_axes():
    L = np.zeros((478, 3))
    L[mr.EYE_R_IDX] = [30.0, 0, 0]   # subject's right: +x RAS
    L[mr.EYE_L_IDX] = [-30.0, 0, 0]
    L[mr.MOUTH_IDX] = [0, 5.0, -60]
    L[mr.NOSE_TIP] = [0, 25.0, -30]
    o, H = mr.head_frame(L)
    assert np.allclose(H @ H.T, np.eye(3), atol=1e-12) and np.linalg.det(H) > 0
    assert H[0] @ [-1, 0, 0] > 0.99  # x_H toward the subject's left
    assert H[2] @ [0, 1, 0] > 0.9    # z_H anterior
    # a camera at yaw +90 sits on the subject's left
    assert (H.T @ mr.camera_on_sphere(90, 0, 1.0)) @ [-1, 0, 0] > 0.99


def test_marker_removed_but_ear_and_nose_kept():
    """A 10 mm ball glued to a head-sized sphere (skin fiducial) is removed; a thin plate (ear) and an elongated
    ridge (nose) of similar volume are kept."""
    from mrirender import remove_compact_protrusions
    n = 160
    z, y, x = np.mgrid[:n, :n, :n].astype(float)
    c = n / 2
    m = (x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2 <= 60 ** 2
    marker = (x - c) ** 2 + (y - c) ** 2 + (z - c - 64) ** 2 <= 5 ** 2
    ear = (np.abs(x - c - 63) <= 1.5) & (np.abs(y - c) <= 12) & (np.abs(z - c) <= 9)
    nose = (np.abs(y - c + 63) <= 3) & (np.abs(x - c) <= 3) & (np.abs(z - c) <= 15)
    # regression (MIDA, no markers): a hollow, compact-looking sliver of ~100 mm3 in a 15 mm box was removed
    shell = ((x - c + 66) ** 2 + (y - c) ** 2 + (z - c) ** 2 <= 7 ** 2) & ((x - c + 66) ** 2 + (y - c) ** 2 + (z - c) ** 2 >= 6 ** 2) & (x < c - 64)
    m2, removed = remove_compact_protrusions(m | marker | ear | nose | shell, (1.0, 1.0, 1.0))
    assert len(removed) == 1
    assert (m2 & marker & ~m).sum() < 0.1 * (marker & ~m).sum()  # a thin fillet at the junction may stay
    assert (m2 & ear & ~m).sum() > 0.5 * (ear & ~m).sum()
    assert (m2 & nose & ~m).sum() > 0.5 * (nose & ~m).sum()


def test_head_mesh_needs_named_config_and_binary_input_is_unbiased(tmp_path):
    """No silent smoothing default: a config name is required. A binary mask (MIDA labels) must not grow: the
    surface of a 40 mm ball stays at 40 mm (an intensity-style Gaussian + 0.15 threshold would push it out)."""
    import nibabel as nib
    import pytest
    from mrirender import head_mesh
    n = 120
    z, y, x = np.mgrid[:n, :n, :n] * 1.0
    ball = ((x - 60) ** 2 + (y - 60) ** 2 + (z - 60) ** 2 <= 40 ** 2).astype(np.uint8)
    p = tmp_path / "ball.nii.gz"
    nib.save(nib.Nifti1Image(ball, np.eye(4)), str(p))
    with pytest.raises(TypeError):
        head_mesh(str(p))
    with pytest.raises(KeyError):
        head_mesh(str(p), "no_such_config")
    qc = {}
    v, _ = head_mesh(str(p), "labels_mida_v1", qc=qc)
    r = np.linalg.norm(v - 60, axis=1)
    assert abs(np.median(r) - 40) < 0.3
    assert qc["mesh_config"]["name"] == "labels_mida_v1" and qc["removed_markers"] == []


def test_background_offset_needs_the_bgsub_config(tmp_path):
    """A T1 stored with a constant air offset (SIMON ses-029): t1_v1 masks the whole volume, t1_bgsub_v1 the head."""
    import pytest
    nib = pytest.importorskip("nibabel")
    pytest.importorskip("skimage")
    from mrirender import MESH_CONFIGS, head_mesh
    assert all("bg_percentile" in c for c in MESH_CONFIGS.values())  # explicit in every config, no default
    assert all("fill_axial_2d" in c for c in MESH_CONFIGS.values())
    n, r = 64, 20.0
    g = np.mgrid[:n, :n, :n].astype(np.float32) - (n - 1) / 2
    ball = (np.sqrt((g ** 2).sum(0)) < r).astype(np.float32)
    p = tmp_path / "offset.nii.gz"
    nib.save(nib.Nifti1Image(272.5 + 3.0 * ball, np.eye(4)), str(p))
    v_box, _ = head_mesh(str(p), "t1_v1")
    assert np.ptp(v_box, axis=0).min() > 2 * r + 15  # the field of view, not the ball
    v, _ = head_mesh(str(p), "t1_bgsub_v1")
    rad = np.linalg.norm(v - (n - 1) / 2, axis=1)
    assert abs(np.median(rad) - r) < 1.5 and rad.max() < r + 3
