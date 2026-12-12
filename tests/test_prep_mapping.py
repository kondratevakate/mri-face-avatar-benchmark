"""The prepped-frame -> render-pixel map must invert the 2D transform and rescale depth consistently."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from run_tddfa import frame_to_image  # noqa: E402


def test_similarity_round_trip_and_depth_scale():
    rng = np.random.default_rng(0)
    V = np.c_[rng.uniform(100, 400, (60, 2)), rng.uniform(0, 80, 60)]  # render px, z in px units
    s, a = 0.4, np.radians(12)
    A = np.array([[s * np.cos(a), -s * np.sin(a), -30.0], [s * np.sin(a), s * np.cos(a), 12.0]])
    F = np.c_[V[:, :2] @ A[:, :2].T + A[:, 2], V[:, 2] * s]  # what 3DDFA would return in the frame
    assert np.allclose(frame_to_image(F, A), V, atol=1e-9)
