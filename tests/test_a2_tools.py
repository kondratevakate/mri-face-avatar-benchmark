"""Tests for the A2 forehead summary (tools/a2_summary.py) on synthetic samples in the head frame."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import a2_summary  # noqa: E402


def _write(d, scan, model, signed):
    # forehead points (head frame: |x| < 45, 40 <= y < 80, z > -15) plus one point outside the forehead mask
    y = np.repeat([45.0, 55.0, 65.0, 75.0], 5)
    xyz = np.c_[np.tile(np.linspace(-20, 20, 5), 4), y, np.full(len(y), 20.0)]
    xyz = np.vstack([xyz, [0.0, -70.0, 20.0]])
    err = np.r_[np.full(20, signed), 99.0]
    np.savez(d / f"{scan}__{model}__grid_y+000_p+00_f050.npz", sample_world=xyz, signed_error=err,
             o=np.zeros(3), H=np.eye(3))


def test_summary_medians_ignore_points_outside_the_forehead(tmp_path):
    for i, s in enumerate([1.0, 2.0, 3.0]):
        _write(tmp_path, f"ixi_{i}", "m", s)
    res = a2_summary.summarize(str(tmp_path), [40, 50, 60, 70, 80], seed=1)
    m = res["models"]["m"]
    assert m["n_scans"] == 3
    assert m["forehead"]["median_signed_mm"] == 2.0
    assert all(b["median_signed_mm"] == 2.0 for b in m["bands"])
    assert abs(res["sigma_mm"] - 10 / np.sqrt(12)) < 1e-12
    json.dumps(res, allow_nan=False)


def test_summary_is_reproducible_with_a_seed(tmp_path):
    for i, s in enumerate([1.0, -2.0, 0.5, 4.0]):
        _write(tmp_path, f"ixi_{i}", "m", s)
    a = a2_summary.summarize(str(tmp_path), [40, 60, 80], seed=7)
    b = a2_summary.summarize(str(tmp_path), [40, 60, 80], seed=7)
    assert a == b


def test_summary_refuses_an_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        a2_summary.summarize(str(tmp_path), [40, 80], seed=1)
