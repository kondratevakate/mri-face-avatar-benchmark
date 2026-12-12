import json
import sys
from pathlib import Path

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from method_table import aggregate, estimate, output_directory, read_inputs, regional_estimates


def row(m,s,v,value,status="ok"):
    return {"method":m,"scan":s,"view":v,"status":status,"kind":"grid","yaw":0,
            "pitch":0,"f_equiv_mm":50,"metrics":{x:{"median_abs":value,"completeness_frac_within":.5}
                                              for x in ("B","C")} if status=="ok" else {}}


def spec():
    return {"methods":["m","c"],"controls":{"m":"c"},"rank_methods":["m","c"],
            "expected_scans":["s1","s2"],"control_semantics":{},"regions":["forehead","nose"]}


def test_cluster_weighting_and_missing_status():
    rows=[row("m","s1",str(v),1) for v in range(20)]+[row("m","s2","0",9),
          row("c","s1","0",4),row("c","s2","0",4),row("m","s2","bad",1,"error:x")]
    result=aggregate(rows,spec(),selection="all",n_boot=100,confidence=.95,seed=1,noise_floor=.3)
    own=next(r for r in result["summaries"] if r["method"]=="m" and r["level"]=="C" and r["subset"]=="own")
    assert own["median_abs_mm"]["estimate"]==5  # scans have equal weight
    assert own["n_available_trials"]==22 and own["n_status_ok"]==21
    common=next(r for r in result["summaries"] if r["method"]=="m" and r["level"]=="C" and r["subset"]=="common")
    assert common["n_views"]==2


def test_h3_pairs_before_aggregation():
    rows=[row(m,s,v,value) for s in ["s1","s2"] for v in ["0","1"]
          for m,value in [("m",1),("c",3)]]
    result=aggregate(rows,spec(),selection="frontal",n_boot=100,confidence=.95,seed=1,noise_floor=.3)
    assert result["h3"][0]["h3_supported"]
    assert result["h3"][0]["method_minus_control_mm"]["ci"]==[-2,-2]


def test_single_scan_does_not_fabricate_ci():
    result=estimate([1],n_boot=10,confidence=.95,rng=np.random.default_rng(0))
    assert result["ci"] is None
    with pytest.raises(ValueError):
        estimate([float("nan")],n_boot=10,confidence=.95,rng=np.random.default_rng(0))


def test_unavailable_rank_and_output_escape(tmp_path):
    result=aggregate([row("m","s1","0",1),row("c","s1","0",2)],spec(),
                     selection="all",n_boot=10,confidence=.95,seed=1,noise_floor=.3)
    assert result["rankings"][0]["tau_b"] is None
    with pytest.raises(ValueError):
        output_directory(tmp_path,tmp_path.parent/"escaped")


def test_duplicate_inputs_rejected(tmp_path):
    (tmp_path/"eval.json").write_text(json.dumps([{"view":"v","status":"no_face","kind":"grid",
                                                  "yaw":0,"pitch":0,"f_equiv_mm":50}]))
    item={"path":"eval.json","method":"m","model":"m","scan":"s"}
    (tmp_path/"manifest.json").write_text(json.dumps({"inputs":[item,item]}))
    with pytest.raises(ValueError,match="Duplicate"):
        read_inputs(tmp_path/"manifest.json")

def test_ranking_reversal_on_identical_support():
    rows=[row("m","s1","0",1),row("c","s1","0",3)]
    rows[0]["metrics"]["B"]["median_abs"]=4
    result=aggregate(rows,spec(),selection="all",n_boot=10,confidence=.95,seed=1,noise_floor=.3)
    assert result["rankings"][-1]["tau_b"]==-1


def test_repository_output_is_forbidden():
    repository=Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError,match="Git"):
        output_directory(repository,repository/"paper"/"generated")


def test_no_common_support_does_not_mix_unmatched_views():
    rows=[row("m","s1","0",1),row("c","s2","1",2)]
    result=aggregate(rows,spec(),selection="all",n_boot=10,confidence=.95,seed=1,noise_floor=.3)
    assert all(r["n_views"]==0 for r in result["summaries"] if r["subset"]=="common")
    assert result["h3"][0]["method_minus_control_mm"]["estimate"] is None

def test_regional_missingness_and_scan_weighting():
    records=[{"scan":"s1","value":{"regions_median_abs":{"forehead":1}}} for _ in range(20)]
    records += [{"scan":"s2","value":{"regions_median_abs":{"forehead":9,"nose":2}}},
                {"scan":"s3","value":{"regions_median_abs":{"forehead":None}}}]
    result=regional_estimates(records,["forehead","nose","chin"],n_boot=50,confidence=.95,seed=2)
    assert result["forehead"]["estimate"]==5
    assert result["forehead"]["n_scans"]==2 and result["forehead"]["n_views"]==21
    assert result["nose"]["estimate"]==2 and result["nose"]["ci"] is None
    assert result["chin"]["estimate"] is None and result["chin"]["n_scans"]==0


def test_regional_analysis_preserves_primary_bootstrap_streams():
    rows=[row(m,s,"0",value) for s in ["s1","s2"] for m,value in [("m",1),("c",2)]]
    for item in rows:
        item["metrics"]["C"]["regions_median_abs"]={"forehead":3}
    settings=dict(selection="all",n_boot=100,confidence=.95,seed=7,noise_floor=.3)
    a=aggregate(rows,spec(),**settings)
    changed=spec(); changed["regions"]=["forehead","nose","chin"]
    b=aggregate(rows,changed,**settings)
    assert a["h3"]==b["h3"]
    assert [r["median_abs_mm"] for r in a["summaries"]]==[r["median_abs_mm"] for r in b["summaries"]]
