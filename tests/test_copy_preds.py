"""copy_preds derives mean-face and op05 variants only where the method wrote them, and replaces stale dirs."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import copy_preds as cp  # noqa: E402


def test_variants_and_stale_stubs(tmp_path):
    b, o = tmp_path / "b", tmp_path / "o"
    (b / "s" / "pred_m").mkdir(parents=True)
    (o / "s").mkdir(parents=True)
    json.dump({"views": []}, open(o / "s" / "meta.json", "w"))
    np.savez(b / "s" / "pred_m" / "v1.npz", status="ok", V=np.zeros((3, 3)), V_mean=np.ones((3, 3)))
    np.savez(b / "s" / "pred_m" / "v2.npz", status="error:X")
    stale = o / "s" / "pred_m"
    stale.mkdir()
    (stale / "old_stub.npz").write_bytes(b"x")
    done = cp.copy_method(str(b), str(o), "m")
    assert done == {"s/m": 2, "s/m_mean": 2}
    assert not (stale / "old_stub.npz").exists()
    assert np.load(o / "s" / "pred_m_mean" / "v1.npz")["V"].sum() == 9
    assert str(np.load(o / "s" / "pred_m_mean" / "v2.npz")["status"]) == "error:X"
    assert not (o / "s" / "pred_m_op05").exists()
