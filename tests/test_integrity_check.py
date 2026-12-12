"""integrity_check flags missing views, missing statuses and non-finite metrics."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import integrity_check as ic  # noqa: E402


def test_flags(tmp_path):
    s = tmp_path / "scan"
    s.mkdir()
    json.dump({"views": [{"name": "a"}, {"name": "b"}]}, open(s / "meta.json", "w"))
    json.dump([{"view": "a", "status": "ok", "m_C": {"face": {"median_abs": float("nan")}}}], open(s / "eval_x.json", "w"))
    json.dump([{"view": "a", "status": "ok", "m_C": {"face": {"median_abs": 1.0}}},
               {"view": "b", "status": "not_run"}], open(s / "eval_y.json", "w"))
    problems, summ = ic.check(str(tmp_path))
    assert any("views 1 != meta 2" in p for p in problems)
    assert any("median_abs = nan" in p for p in problems)
    assert not any("eval_y" in p for p in problems)
    assert summ["scan/eval_y.json"] == {"ok": 1, "not_run": 1}
