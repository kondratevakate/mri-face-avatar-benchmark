"""Tests for the SIMON run-1/run-2 avatar repeatability tools (tools/simrt_agg.py, tools/simrt_direct.py)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import simrt_agg  # noqa: E402
import simrt_direct  # noqa: E402

FRONT = "grid_y+000_p+00_f050"
REG = ["forehead", "temples", "periorbital", "nose", "cheeks", "lips", "chin"]


def _row(v, face, reg):
    return [{"view": "grid_y-030_p-15_f050", "status": "not_run_filtered"},
            {"view": FRONT, "status": "ok", f"{v}_C": {"face": {"median_abs": face,
                                                                 "regions_median_abs": {g: reg for g in REG}}}}]


def test_procrustes_recovers_similarity_transform():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 3))
    th = 0.4
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    b = 1.3 * a @ R.T + np.array([5.0, -2.0, 1.0])
    assert np.allclose(simrt_direct.procrustes(b, a), a, atol=1e-9)


def test_agg_abs_difference_and_incomplete_pairs(tmp_path):
    for scan, face, reg in [("simrt_001_r1", 1.0, 2.0), ("simrt_001_r2", 1.3, 1.5), ("simrt_002_r1", 1.0, 1.0)]:
        (tmp_path / scan).mkdir()
        (tmp_path / scan / "eval_ext-m.json").write_text(json.dumps(_row("m", face, reg)))
    out = tmp_path / "rep.json"
    simrt_agg.main(tmp_path, out)
    res = json.loads(out.read_text())
    assert res["pairs"] == ["simrt_001"]
    m = res["methods"]["m"]
    assert m["n_pairs"] == 1
    assert abs(m["median_over_pairs"]["face"] - 0.3) < 1e-12
    assert abs(m["median_over_pairs"]["nose"] - 0.5) < 1e-12


def _direct_fixture(tmp_path, shift_px, eye_mouth_mm=60.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    V = rng.normal(scale=50.0, size=(5023, 3))  # predicted vertices are in image px
    masks = {"face": np.arange(0, 3000), "nose": np.arange(100, 200)}
    with open(tmp_path / "masks.pkl", "wb") as f:
        pickle.dump(masks, f)
    for s in ("r1", "r2"):
        d = tmp_path / "preds" / f"simrt_001_{s}" / "pred_deca"
        d.mkdir(parents=True)
        W = V.copy()
        if s == "r2":
            W[:10] += np.array([shift_px, 0.0, 0.0])  # a few vertices move; the rest fix the alignment
        np.savez(d / f"{FRONT}.npz", V=W, V_mean=W, status="ok")
        e = tmp_path / "eval" / f"simrt_001_{s}"
        e.mkdir(parents=True)
        (e / "meta.json").write_text(json.dumps({"eye_mouth_mm": eye_mouth_mm, "target_px": 120.0}))
    out = tmp_path / "direct.json"
    simrt_direct.main(tmp_path / "preds", tmp_path / "eval", tmp_path / "masks.pkl", out)
    return json.loads(out.read_text())["methods"]


def test_direct_identical_meshes_give_zero(tmp_path):
    res = _direct_fixture(tmp_path, 0.0)
    assert res["deca"]["n_pairs"] == 1
    assert res["deca"]["median_over_pairs"]["face"] < 1e-6


def test_direct_converts_pixels_to_mm(tmp_path):
    # vertices 0..9 of the nose region move by 40 px; at 60 mm / 120 px that is about 20 mm (Procrustes spreads a
    # little of it), so the nose median must be near 0 because only 10 of 100 nose vertices move, and the
    # per-pair scale must be recorded as 0.5 mm/px
    res = _direct_fixture(tmp_path, 40.0)
    assert abs(res["deca"]["per_pair"]["simrt_001"]["mm_per_px"] - 0.5) < 1e-12
    assert res["deca"]["median_over_pairs"]["nose"] < 0.5


def test_direct_refuses_missing_scale(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        simrt_direct.mm_per_px(_write_meta(tmp_path))


def _write_meta(tmp_path):
    p = tmp_path / "meta.json"
    p.write_text(json.dumps({"size": 512}))
    return p


def test_direct_distance_scales_with_mm_per_px(tmp_path):
    # the same pixel geometry at twice the mm-per-pixel must give twice the distance (would fail if px were used as mm)
    a = _direct_fixture(tmp_path / "a", 40.0, eye_mouth_mm=60.0)["deca"]["per_pair"]["simrt_001"]["face"]
    b = _direct_fixture(tmp_path / "b", 40.0, eye_mouth_mm=120.0)["deca"]["per_pair"]["simrt_001"]["face"]
    assert a > 0
    assert abs(b / a - 2.0) < 1e-6


def test_cloud_distance_ignores_similarity_and_point_order():
    # the same surface sampled twice, the second copy shuffled, scaled, rotated and shifted: no correspondence, yet
    # the aligned nearest-neighbour distance is near zero; a real 2-unit bump on part of it is seen
    pytest = __import__("pytest")
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    u, v = rng.uniform(-40, 40, (2, 6000))
    a = np.c_[u, v, 0.02 * u ** 2 + 0.01 * v ** 2 + 5 * np.sin(u / 9)]
    t = np.radians(4)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    b = 1.03 * a[rng.permutation(len(a))] @ R.T + np.array([1.5, -1.0, 0.8])
    assert simrt_direct.cloud_distance(b, a) < 0.4
    bump = a.copy()
    bump[:, 2] += 4.0 * (np.abs(bump[:, 0]) < 20)
    d = simrt_direct.cloud_distance(bump, a)
    assert 0.5 < d < 4.0
    assert simrt_direct.cloud_distance(bump, a) == d  # fixed seed: same number on a second call
