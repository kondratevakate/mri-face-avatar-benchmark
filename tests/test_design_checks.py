"""Synthetic checks for the design-check summaries (saved evaluation files only, no meshes)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import design_checks as dc  # noqa: E402
import facefit_check as fc  # noqa: E402


def _row(view, kind, model, b, c, scale=1.0, cov=0.5):
    face = lambda e: {"median_abs": e, "completeness_frac_within": cov}  # noqa: E731
    return {"view": view, "kind": kind, "status": "ok", f"{model}_B": {"face": face(b)},
            f"{model}_C": {"face": face(c), "icp_scale": scale}}


def _write(root, scan, name, rows):
    os.makedirs(os.path.join(root, scan), exist_ok=True)
    json.dump(rows, open(os.path.join(root, scan, name), "w"))


def test_only_the_requested_view_is_read(tmp_path):
    # a method with many views must not be pooled over them: the frontal value is 1.0, the others 9.0
    root = str(tmp_path)
    for i in range(5):
        rows = [_row(dc.FRONTAL, "grid", "tddfa", 2.0, 1.0)] + \
               [_row(f"grid_y+{y:03d}_p+00_f050", "grid", "tddfa", 9.0, 9.0) for y in (15, 30)]
        _write(root, f"s{i}", "eval.json", rows)
    ev = dc.load_view(root, dc.FRONTAL)
    res = dc.summarize(ev, np.random.default_rng(0))
    assert res["methods"]["tddfa"]["C"]["median"] == 1.0 and res["methods"]["tddfa"]["B"]["median"] == 2.0
    assert res["methods"]["tddfa"]["C"]["n_scans"] == 5


def test_paired_difference_and_scale(tmp_path):
    root = str(tmp_path)
    for i in range(6):
        _write(root, f"s{i}", "eval_ext-uika.json", [_row(dc.FRONTAL, "grid", "uika", 3.0 + i, 2.5 + i, scale=1.1)])
        _write(root, f"s{i}", "eval_ext-uika_mean.json", [_row(dc.FRONTAL, "grid", "uika_mean", 2.0 + i, 2.0 + i)])
    res = dc.summarize(dc.load_view(root, dc.FRONTAL), np.random.default_rng(0))
    d = res["vs_default_face"]["uika"]
    assert abs(d["B"]["median"] - 1.0) < 1e-12 and abs(d["C"]["median"] - 0.5) < 1e-12
    assert d["C"]["ci95"] == [0.5, 0.5] and res["methods"]["uika"]["C"]["icp_scale"]["median"] == 1.1


def test_failed_and_unscored_rows_are_skipped(tmp_path):
    root = str(tmp_path)
    _write(root, "s0", "eval.json", [{"view": dc.FRONTAL, "kind": "grid", "status": "no_face"}])
    _write(root, "s1", "eval.json", [{"view": dc.FRONTAL, "kind": "grid", "status": "ok",
                                      "tddfa_C": {"face": {"n_pred_in_mask": 3}, "icp_scale": 1.0}}])
    assert dc.load_view(root, dc.FRONTAL) == {}


def test_facefit_summary_pairs_method_with_default_face():
    lv = lambda e: {"median_abs": e, "coverage": 0.3}  # noqa: E731
    rows = {f"s{i}/lam": {"status": "ok", "V": {"B": lv(3.0), "C": lv(3.5), "C_face": lv(2.5)},
                          "V_mean": {"B": lv(2.0), "C": lv(2.5), "C_face": lv(2.0)}} for i in range(4)}
    rows["s9/lam"] = {"status": "no_face"}
    res = fc.summarize(rows, ["lam"], np.random.default_rng(0))["lam"]
    assert res["n_ok"] == 4 and res["n_failed"] == 1
    assert res["V_minus_V_mean"]["C_face"]["median"] == 0.5 and res["V_minus_V_mean"]["C"]["median"] == 1.0
    assert "V_op05" not in res
