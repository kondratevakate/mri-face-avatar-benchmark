"""ageing_delta.simon_t1: SIMON sessions with an acq- label (ses-032) must resolve, ambiguity must raise."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ageing_delta import simon_t1  # noqa: E402


def _touch(d, name):
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name), "w").close()


def test_plain_and_acq_labelled_runs(tmp_path):
    a = tmp_path / "ses-031" / "anat"
    _touch(a, "sub-032633_ses-031_run-1_T1w.nii.gz")
    b = tmp_path / "ses-032" / "anat"
    _touch(b, "sub-032633_ses-032_acq-10iso_run-1_T1w.nii.gz")
    _touch(b, "sub-032633_ses-032_acq-08iso_run-2_T1w.nii.gz")
    assert simon_t1(str(tmp_path), "ses-031", "1").endswith("ses-031_run-1_T1w.nii.gz")
    assert simon_t1(str(tmp_path), "ses-032", "1").endswith("acq-10iso_run-1_T1w.nii.gz")
    with pytest.raises(FileNotFoundError):
        simon_t1(str(tmp_path), "ses-031", "2")


def test_two_matches_raise(tmp_path):
    a = tmp_path / "ses-040" / "anat"
    _touch(a, "sub-032633_ses-040_acq-x_run-1_T1w.nii.gz")
    _touch(a, "sub-032633_ses-040_acq-y_run-1_T1w.nii.gz")
    with pytest.raises(FileNotFoundError):
        simon_t1(str(tmp_path), "ses-040", "1")
