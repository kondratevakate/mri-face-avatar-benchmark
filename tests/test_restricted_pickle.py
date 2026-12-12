"""gpu/common.restricted_pickle: allowlisted globals load, anything else (e.g. os.system) is refused."""
import collections
import io
import os
import pickle
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))
from common import restricted_pickle  # noqa: E402


def test_allowlisted_objects_load():
    obj = collections.OrderedDict(a=1)
    assert restricted_pickle.load(io.BytesIO(pickle.dumps(obj))) == obj


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_other_globals_are_refused():
    with pytest.raises(pickle.UnpicklingError):
        restricted_pickle.load(io.BytesIO(pickle.dumps(_Evil())))
