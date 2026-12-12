"""Tests for the frontal-frame fallback in src/render_grid.py (find_frame, tilted) with a fake landmark detector."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import mrirender as mr  # noqa: E402
import render_grid as rg  # noqa: E402

H0 = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
O0 = np.zeros(3)


def face_landmarks():
    """478 landmarks of a plausible face in world coordinates: eyes above the mouth, nose in front."""
    L = np.zeros((478, 3))
    L[mr.EYE_R_IDX] = [30.0, 0, 20]
    L[mr.EYE_L_IDX] = [-30.0, 0, 20]
    L[mr.MOUTH_IDX] = [0.0, 0, -40]
    L[mr.NOSE_TIP] = [0.0, 20, 0]
    L[mr.CHIN] = [0.0, 0, -70]
    return L


def test_tilted_keeps_a_rotation_and_identity_at_zero():
    assert np.allclose(rg.tilted(H0, 0, 0), H0)
    H = rg.tilted(H0, 20, -10)
    assert np.allclose(H @ H.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(H), np.linalg.det(H0))


def test_untilted_scan_keeps_the_refine_frame():
    calls = []

    def fake(o, H, tag):
        calls.append(tag)
        return face_landmarks()
    L3, src = rg.find_frame(fake, O0, H0)
    assert calls == ["init", "refine"]
    assert src == {"init_tilt_deg": [0, 0], "refine": True}


def test_no_face_untilted_tries_the_next_tilt():
    def fake(o, H, tag):
        if tag == "init" and np.allclose(H, H0):
            raise RuntimeError("no face found on the init frontal render (faces:0)")
        return face_landmarks()
    _, src = rg.find_frame(fake, O0, H0)
    assert src["init_tilt_deg"] == list(rg.INIT_TILTS[1]) and src["refine"]


def test_refine_failure_falls_back_to_init_landmarks():
    init = face_landmarks()

    def fake(o, H, tag):
        if tag == "refine":
            raise RuntimeError("frame landmarks fall off the surface on the refine render")
        return init
    L3, src = rg.find_frame(fake, O0, H0)
    assert L3 is init
    assert src["refine"] is False and "fall off" in src["refine_error"]


def test_no_tilt_gives_a_face_raises():
    def fake(o, H, tag):
        raise RuntimeError("no face found on the init frontal render (faces:0)")
    with pytest.raises(RuntimeError, match="no usable frontal frame"):
        rg.find_frame(fake, O0, H0)
