"""strip_eyeballs removes exactly the masked FLAME vertices and refuses non-FLAME sizes."""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import strip_eyeballs as se  # noqa: E402


def test_strip_and_size_check(tmp_path):
    pk = tmp_path / "m.pkl"
    pickle.dump({"left_eyeball": np.array([0, 1]), "right_eyeball": np.array([5022])}, open(pk, "wb"))
    eye = se.eyeball_index(str(pk))
    assert list(eye) == [0, 1, 5022]
    d = tmp_path / "out" / "s" / "pred_deca"
    d.mkdir(parents=True)
    V = np.arange(5023 * 3, dtype=float).reshape(5023, 3)
    np.savez(d / "v.npz", status="ok", V=V)
    np.savez(d / "w.npz", status="no_face")
    assert se.strip(str(tmp_path / "out"), "deca", eye) == 1
    with np.load(tmp_path / "out" / "s" / "pred_deca_noeye" / "v.npz") as z:
        assert z["V"].shape == (5020, 3) and z["V"][0, 0] == 6.0
    np.savez(d / "v.npz", status="ok", V=np.zeros((10, 3)))
    with pytest.raises(SystemExit):
        se.strip(str(tmp_path / "out"), "deca", eye)
