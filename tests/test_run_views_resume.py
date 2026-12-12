"""RESUME=1 keeps finished views and recomputes only missing or truncated ones (VM stopped mid-run, 2026-11-08)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))
import common  # noqa: E402


def _bundle(tmp_path, names):
    s = tmp_path / "scan"
    (s / "views").mkdir(parents=True)
    n = len(names)
    np.savez(s / "landmarks.npz", names=np.array(names), lm68=np.zeros((n, 68, 2)), status=np.array(["ok"] * n),
             mp478=np.zeros((n, 478, 2)), f_px=np.full(n, 500.0), size=np.array(512))
    return tmp_path


def test_resume_skips_finished_and_redoes_truncated(tmp_path, monkeypatch):
    b = _bundle(tmp_path, ["a", "b", "c"])
    out = b / "scan" / "pred_m"
    out.mkdir()
    np.savez_compressed(out / "a.npz", status="ok", V=np.zeros((60, 3)))
    (out / "b.npz").write_bytes(b"truncated")
    calls = []

    def fn(png, lm, f, size):
        calls.append(os.path.basename(png))
        return {"V": np.random.rand(60, 3) * 100}

    monkeypatch.setenv("RESUME", "1")
    summary = common.run_views(str(b), "m", "test", fn)
    assert sorted(calls) == ["b.png", "c.png"]
    assert summary["scan"]["ok"] == 3


def test_view_filter_runs_subset_then_resume_fills_the_rest(tmp_path, monkeypatch):
    b = _bundle(tmp_path, ["grid_y+000_p+00", "grid_y+060_p+00", "grid_y-030_p+00"])
    calls = []

    def fn(png, lm, f, size):
        calls.append(os.path.basename(png))
        return {"V": np.ones((60, 3))}

    monkeypatch.setenv("VIEW_FILTER", r"_y[+-]0[0-3]0_")
    monkeypatch.delenv("RESUME", raising=False)
    common.run_views(str(b), "m", "test", fn)
    assert sorted(calls) == ["grid_y+000_p+00.png", "grid_y-030_p+00.png"]
    assert not (b / "scan" / "pred_m" / "grid_y+060_p+00.npz").exists()
    calls.clear()
    monkeypatch.delenv("VIEW_FILTER")
    monkeypatch.setenv("RESUME", "1")
    summary = common.run_views(str(b), "m", "test", fn)
    assert calls == ["grid_y+060_p+00.png"]
    assert summary["scan"]["ok"] == 3


def test_without_resume_everything_reruns(tmp_path, monkeypatch):
    b = _bundle(tmp_path, ["a"])
    (b / "scan" / "pred_m").mkdir()
    np.savez_compressed(b / "scan" / "pred_m" / "a.npz", status="ok", V=np.zeros((60, 3)))
    calls = []
    monkeypatch.delenv("RESUME", raising=False)
    common.run_views(str(b), "m", "test", lambda *a: calls.append(1) or {"V": np.ones((60, 3))})
    assert calls == [1]
