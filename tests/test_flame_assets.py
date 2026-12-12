"""The FLAME pickle reader must refuse anything outside its allowlist."""
import io
import os
import pickle
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from flame_assets import _Unpickler  # noqa: E402


def test_unpickler_refuses_a_callable_outside_the_allowlist():
    payload = pickle.dumps(os.getcwd)  # a reference to a function in a module that is not allowed
    with pytest.raises(pickle.UnpicklingError):
        _Unpickler(io.BytesIO(payload)).load()


def test_unpickler_reads_plain_containers_and_arrays():
    import numpy as np
    obj = {"v_template": np.arange(6.0).reshape(2, 3), "f": [[0, 1, 2]]}
    back = _Unpickler(io.BytesIO(pickle.dumps(obj))).load()
    assert back["v_template"].shape == (2, 3) and back["f"] == [[0, 1, 2]]
