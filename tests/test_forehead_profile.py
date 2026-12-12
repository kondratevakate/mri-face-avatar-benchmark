import sys
from pathlib import Path

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from forehead_profile import profile, criteria_table


def call(xyz,err,**kw):
    return profile(np.array(xyz,float),np.array(err,float),np.zeros(3),np.eye(3),
                   edges_mm=[40,60,80],sigma_mm=4,level=kw.get("level","C"))


def test_signed_profile_and_masked_gaussian():
    result=call([[0,45,20],[0,65,20],[60,50,20]],[-2,3,1000])
    assert result[0]["median_signed_mm"]==-2
    assert result[1]["median_signed_mm"]==3
    assert result[0]["gaussian_signed_mm"]==-2  # outside-forehead value excluded


def test_head_frame_translation_and_rotation():
    head=np.array([[0,45,20],[0,65,20]])
    axes=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    o=np.array([10,20,30])
    result=profile(head@axes+o,[-1,2],o,axes,edges_mm=[40,60,80],sigma_mm=4,level="C")
    assert result[0]["median_signed_mm"]==-1


def test_no_extrapolation_and_nan():
    result=call([[0,41,20],[0,65,20]],[1,float("nan")])
    assert result[1]["n_samples"]==0
    assert result[1]["median_signed_mm"] is None
    assert result[1]["gaussian_signed_mm"] is None


def test_wrong_level_and_alignment_rejected():
    with pytest.raises(ValueError,match="level C"):
        call([[0,50,20]],[1],level="B")
    with pytest.raises(ValueError,match="matching"):
        call([[0,50,20]],[1,2])


def test_criteria_require_sources_and_four_records():
    with pytest.raises(ValueError):
        criteria_table({})
    record={"source":"HANDOFF A2","status":"unknown","evidence":"not measured","limitation":"pending"}
    result=criteria_table({k:record for k in ["same_session","between_session","jaw","posture"]})
    assert len(result)==4 and result[-1]["status"]=="unknown"
