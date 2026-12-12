"""Skin extraction bias on a synthetic ball (backlog item 2026-11-23, src/skin_shift.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_variant_grid_contains_the_base_config_and_is_explicit():
    import mrirender as mr
    import skin_shift as s
    assert s.VARIANTS["skinshift_thr0.15_ms1.0"] == mr.MESH_CONFIGS["t1_v1"]
    assert len(s.VARIANTS) == 9 and len(s.SYN_VARIANTS) == 9
    assert all(c["remove_markers"] is False for c in s.SYN_VARIANTS.values())


def test_t1_v1_pushes_a_ball_surface_outward_and_lower_threshold_pushes_further(tmp_path):
    """Documents the current bias: with a 0.5 mm acquisition blur the 0.15 x p99 threshold after the 0.7 mm
    intensity Gaussian puts the surface of a 15 mm ball about 0.8 mm outside the true surface (measured
    2026-11-23: 0.82), and threshold 0.10 lies further out than 0.20."""
    nib = pytest.importorskip("nibabel")
    pytest.importorskip("skimage")
    import mrirender as mr
    import skin_shift as s
    a, truth = s._volume("ball", 15.0, np.random.default_rng(0))
    p = tmp_path / "ball.nii.gz"
    nib.save(nib.Nifti1Image(a, np.eye(4)), str(p))
    med = {}
    for thr in ("0.10", "0.15", "0.20"):
        v, _ = mr.head_mesh(str(p), f"skinshift_thr{thr}_ms1.0_nomarkers")
        med[thr] = float(np.median(np.linalg.norm(v - np.array(truth["center"]), axis=1)) - truth["radius"])
    assert 0.5 < med["0.15"] < 1.2
    assert med["0.10"] > med["0.15"] > med["0.20"]


def test_ageing_mesh_config_flag_is_explicit_and_checked():
    import pytest as _pt
    import ageing_delta as ad
    import skin_shift  # noqa: F401 - registers the variants
    argv, name = ad.pop_mesh_config(["x", "out", "ref", "1", "--mesh-config", "skinshift_thr0.10_ms1.0"])
    assert argv == ["x", "out", "ref", "1"] and name == "skinshift_thr0.10_ms1.0"
    assert ad.pop_mesh_config(["x", "out", "ref", "1"]) == (["x", "out", "ref", "1"], None)
    with _pt.raises(ValueError):
        ad.pop_mesh_config(["x", "out", "ref", "1", "--mesh-config", "no_such_config"])
