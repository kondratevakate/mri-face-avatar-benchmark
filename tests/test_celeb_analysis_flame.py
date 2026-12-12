"""The FLAME-method loaders must recover a known residual, in size and direction, from outputs stored the way
the runners store them: image pixels with y DOWN (a mirrored frame relative to the model)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import flame_assets  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.isfile(flame_assets.MODEL), reason="FLAME files not on this machine")

TH = 0.25
RZ = np.array([[np.cos(TH), -np.sin(TH), 0], [np.sin(TH), np.cos(TH), 0], [0, 0, 1]])


def to_image(X, scale=2.3):
    """Model frame (mm, y up) -> image pixels as the runners write them (x right, y down, z toward the viewer)."""
    return (scale * X @ RZ.T) * np.array([1.0, -1.0, 1.0]) + np.array([255.0, 260.0, -35.0])


def sample_surface(F, V, n, rng):
    tri = F["f"][rng.integers(0, len(F["f"]), n)]
    w = rng.dirichlet(np.ones(3), n)
    return (V[tri] * w[:, :, None]).sum(1)


def smooth_offset(F):
    from celeb_s1b_time import vertex_normals
    n = vertex_normals(F["v"], F["f"])
    return n * (1.5 * np.sin(F["v"][:, 0] / 25.0) * np.cos(F["v"][:, 1] / 30.0))[:, None]  # up to 1.5 mm


def expected_mesh_residual(F, off):
    from celeb_s1_metrics import umeyama, apply
    face = F["face"]
    Va = apply(umeyama((F["v"] + off)[face], F["v"][face]), F["v"] + off)
    return (Va - F["v"])[face]


def test_mesh_residual_recovers_size_and_direction_from_image_pixels():
    """Regression for 2026-11-15: outputs are in a mirrored (y-down) frame. A similarity fitted without undoing
    the mirror gave a scale about 21 % too small and a wrong rotation, and no test noticed."""
    from celeb_frames import mesh_residual, mean_frame
    F = flame_assets.load()
    off = smooth_offset(F)
    r = mesh_residual(to_image(F["v"] + off), to_image(F["v"]), F["v"], F["face"])
    want = expected_mesh_residual(F, off)
    assert np.abs(r - want).max() < 1e-6          # same vectors: size and direction, in the mean frame
    with pytest.raises(ValueError):                # a mirrored template must be refused, not fitted badly
        mean_frame(to_image(F["v"])[F["face"]], F["v"][F["face"]])


def test_cloud_residual_with_a_mesh_template_as_uika():
    from celeb_analysis_flame import cloud_residual
    from celeb_s1b_time import vertex_normals
    F = flame_assets.load()
    rng = np.random.default_rng(3)
    off = smooth_offset(F)
    r1, gap = cloud_residual(to_image(sample_surface(F, F["v"] + off, 150000, rng)), to_image(F["v"]), F)
    want = expected_mesh_residual(F, off)
    assert gap < 0.02
    # The cloud route sees displacement across the surface, not sliding along it, and removes the similarity by
    # nearest points instead of correspondences, so it follows the mesh route without equalling it.
    nrm = vertex_normals(F["v"], F["f"])[F["face"]]
    assert np.corrcoef((r1 * nrm).sum(1), (want * nrm).sum(1))[0, 1] > 0.9
    # What the ladder needs: a second, independent sampling of the same surface reads the same residual.
    r2, _ = cloud_residual(to_image(sample_surface(F, F["v"] + off, 150000, rng)), to_image(F["v"]), F)
    assert np.median(np.linalg.norm(r1 - r2, axis=1)) < 0.1


def test_cloud_residual_with_a_point_set_template_as_lam():
    """LAM stores its template as 20,018 points of a FLAME head without the FLAME vertex order: the mean shape
    has to be placed into that cloud first."""
    from celeb_analysis_flame import cloud_residual
    from celeb_s1b_time import vertex_normals
    F = flame_assets.load()
    rng = np.random.default_rng(5)
    off = smooth_offset(F)
    Vm = to_image(sample_surface(F, F["v"], 20018, rng))
    V = to_image(sample_surface(F, F["v"] + off, 20018, rng))
    r, gap = cloud_residual(V, Vm, F)
    want = expected_mesh_residual(F, off)
    nrm = vertex_normals(F["v"], F["f"])[F["face"]]
    assert gap < 0.03
    assert np.corrcoef((r * nrm).sum(1), (want * nrm).sum(1))[0, 1] > 0.85
    zero, _ = cloud_residual(to_image(sample_surface(F, F["v"], 20018, rng)), Vm, F)  # no identity offset
    assert np.median(np.linalg.norm(zero, axis=1)) < 0.25 * np.median(np.linalg.norm(r, axis=1))


def test_load_method_and_mirror(tmp_path):
    from celeb_analysis_flame import load_method, flame_frame, mirror_residual
    F = flame_assets.load()
    off = smooth_offset(F)
    np.savez(tmp_path / "j00003.npz", status="ok", V=to_image(F["v"] + off).astype(np.float32),
             V_mean=to_image(F["v"]).astype(np.float32), runtime_s=0.1)
    np.savez(tmp_path / "j00001.npz", status="no_face", runtime_s=0.0)
    R, ok, status, _ = load_method(str(tmp_path), 5, F)
    assert ok.tolist() == [False, False, False, True, False] and status == {"ok": 1, "no_face": 1}
    assert np.abs(R[3] - expected_mesh_residual(F, off)).max() < 1e-3  # float32 storage
    # a left-right symmetric smooth residual field must come back unchanged from the mirror (interpolated, because
    # the FLAME mesh is not vertex-symmetric); the same field read through a nearest-vertex index map would not
    T = flame_frame(F)
    field = np.c_[0.02 * T["u"][:, 0], 0.02 * T["u"][:, 1], 0.01 * np.abs(T["u"][:, 0])].astype(np.float32)
    err = np.linalg.norm(mirror_residual(field, T) - field, axis=1)
    # field gradient 0.02 mm per mm: interpolation leaves about 0.01 mm, a tenth of the L0 distances measured
    # (the largest error, about 0.07 mm, is at the border of the mask, where the neighbours lie on one side)
    assert np.median(err) < 0.02 and err.max() < 0.1
