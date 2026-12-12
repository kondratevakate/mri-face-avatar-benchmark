"""paper_analysis: the scanner fixed-effect model recovers a known age slope under scanner offsets; the permutation
null does not reject when there is no slope; method tables pair controls by view."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import paper_analysis as pa  # noqa: E402


def _sessions(slope_per_year, rng, offset_by_scanner=None):
    offs = offset_by_scanner or {"A": 0.0, "B": 2.0, "C": -1.5}
    s = []
    for m, off in offs.items():
        for age in np.linspace(30, 45, 8):
            v = slope_per_year * age + off + rng.normal(0, 0.1)
            s.append({"row": len(s), "age": float(age), "model": m, **{g: v for g in pa.REGIONS}})
    return s


def test_fixed_effect_recovers_slope_despite_scanner_offsets():
    rng = np.random.default_rng(0)
    pa.N_BOOT = 200
    out = pa.scanner_and_ageing(_sessions(0.05, rng), rng)["forehead"]
    assert abs(out["beta_mm_per_decade"] - 0.5) < 0.1
    assert out["beta_ci95"][0] < 0.5 < out["beta_ci95"][1]
    assert out["beta_perm_p"] < 0.05
    assert 0.05 < out["sigma_w_mm"] < 0.2
    assert out["sigma_scan_mm"] > 1.0


def test_permutation_does_not_reject_without_slope():
    rng = np.random.default_rng(1)
    pa.N_BOOT = 200
    out = pa.scanner_and_ageing(_sessions(0.0, rng), rng)["nose"]
    assert out["beta_perm_p"] > 0.05


def test_nan_region_is_missing(tmp_path):
    import json
    p = tmp_path / "a.json"
    json.dump([{"row": 1, "age": 30.0, "model": "A", "status": "ok",
                "regions_median_mm": {**{g: 0.1 for g in pa.REGIONS}, "chin": float("nan")}}], open(p, "w"))
    s = pa.load_sessions(str(p))
    assert s[0]["chin"] is None and s[0]["nose"] == 0.1


def test_longitudinal_slope_minus_one_for_a_frozen_avatar(tmp_path):
    import json
    rng = np.random.default_rng(0)
    pa.N_BOOT = 100
    sessions = []
    for row in range(1, 7):
        dm = {g: float(rng.normal(0, 1)) for g in pa.REGIONS}
        sessions.append({"row": row, "age": 30.0 + row, "model": "A", **dm})
        d = tmp_path / f"simon_r{row}"
        d.mkdir()
        frozen = {g: -dm[g] + 0.3 for g in pa.REGIONS}  # the avatar keeps its own shape: error = -change + bias
        follow = {g: 0.3 for g in pa.REGIONS}  # the avatar follows the change exactly
        json.dump([{"view": "v", "status": "ok", "fz_C": {"face": {"regions_median_signed": frozen}},
                    "fw_C": {"face": {"regions_median_signed": follow}}}], open(d / "eval_x.json", "w"))
    out = pa.longitudinal(str(tmp_path), sessions, rng)
    assert abs(out["fz"]["b"] + 1) < 1e-9 and abs(out["fz"]["fraction_of_change_seen"]) < 1e-9
    assert abs(out["fw"]["b"]) < 1e-9


def test_control_difference_is_paired_by_view():
    ev = {("s1", "gagavatar"): [{"view": "a", "kind": "grid", "median_abs": 2.0},
                                {"view": "b", "kind": "grid", "median_abs": 3.0}],
          ("s1", "gagavatar_mean"): [{"view": "a", "kind": "grid", "median_abs": 1.5}]}
    pa.N_BOOT = 50
    out = pa.vs_control(ev, np.random.default_rng(0))
    assert out["gagavatar"]["median_diff_mm"] == 0.5


def test_longitudinal_compares_with_control_on_the_same_draws(tmp_path, monkeypatch):
    """A following avatar against a frozen control: difference +1 on every draw (CI collapses to 1)."""
    import json
    rng = np.random.default_rng(3)
    pa.N_BOOT = 100
    monkeypatch.setattr(pa, "CONTROL", {"fw": "fz"})
    sessions = []
    for row in range(1, 7):
        dm = {g: float(rng.normal(0, 1)) for g in pa.REGIONS}
        sessions.append({"row": row, "age": 30.0 + row, "model": "A", **dm})
        d = tmp_path / f"simon_r{row}"
        d.mkdir()
        json.dump([{"view": "v", "status": "ok",
                    "fz_C": {"face": {"regions_median_signed": {g: -dm[g] for g in pa.REGIONS}}},
                    "fw_C": {"face": {"regions_median_signed": {g: 0.1 for g in pa.REGIONS}}}}],
                  open(d / "eval_x.json", "w"))
    out = pa.longitudinal(str(tmp_path), sessions, rng)
    v = out["fw"]["vs_fz"]
    assert abs(v["b_minus_control"] - 1) < 1e-9
    assert abs(v["ci95"][0] - 1) < 1e-9 and abs(v["ci95"][1] - 1) < 1e-9


def test_eyeball_free_methods_are_compared_with_an_eyeball_free_control():
    for m, c in pa.CONTROL.items():
        assert m.endswith("_noeye") == c.endswith("_noeye"), (m, c)


def test_every_flame_method_has_a_mean_face_control_with_and_without_eyeballs():
    for m in pa.FLAME_METHODS:
        assert pa.CONTROL[m] == m + "_mean"
        assert pa.CONTROL[m + "_noeye"] == m + "_mean_noeye"


def test_eyeballs_removed_is_the_primary_flame_result():
    # the PI 2026-11-09: FLAME eyeballs behind closed MRI lids are not a fair comparison
    assert pa.variant("deca_noeye") == "run" and pa.variant("deca") == "sensitivity"
    assert pa.variant("gagavatar_mean_noeye") == "template" and pa.variant("mica_mean") == "template"
    assert pa.variant("uika") == "run" and pa.variant("lam_op05") == "sensitivity"
    assert pa.label("smirk_noeye") == "SMIRK" and "eyeballs" in pa.label("smirk")


def test_within_scanner_h8_uses_only_same_scanner_pairs(tmp_path):
    """Frozen avatar: b = -1 from same-scanner pairs. A scanner offset added to the MRI change of scanner B only (an
    avatar that does not see it) must not change b, because cross-scanner pairs are never formed."""
    import json
    rng = np.random.default_rng(1)
    pa.N_BOOT = 50
    sessions = []
    for row in range(1, 9):
        model = "A" if row <= 4 else "B"
        dm = {g: float(rng.normal(0, 1)) for g in pa.REGIONS}
        sessions.append({"row": row, "age": 30.0 + row, "model": model,
                         **{g: dm[g] + (5.0 if model == "B" else 0.0) for g in pa.REGIONS}})
        d = tmp_path / f"simon_r{row}"
        d.mkdir()
        frozen = {g: -dm[g] for g in pa.REGIONS}
        json.dump([{"view": "v", "status": "ok", "fz_C": {"face": {"regions_median_signed": frozen}}}],
                  open(d / "eval_x.json", "w"))
    out = pa.longitudinal_within_scanner(str(tmp_path), sessions, rng)
    assert abs(out["fz"]["b"] + 1) < 1e-9
    assert out["fz"]["scanner_models"] == ["A", "B"]


def test_h8_view_selection_never_mixes_filtered_files():
    rows = [{"view": pa.FRONTAL, "status": "ok"}, {"view": "grid_y+030_p+00_f050", "status": "not_run_filtered"}]
    assert pa.use_rows(rows, None) == []                     # 9-view analysis skips a budget-filtered file
    assert pa.use_rows(rows, pa.FRONTAL) == rows[:1]          # frontal analysis takes the frontal row
    full = [{"view": pa.FRONTAL, "status": "ok"}, {"view": "grid_y+030_p+00_f050", "status": "ok"}]
    assert pa.use_rows(full, None) == full


def _h8_fixture(tmp_path, n_sessions=50, methods=("m1", "m2", "m3", "m4")):
    import json
    rng = np.random.default_rng(7)
    sessions = []
    for row in range(1, n_sessions + 1):
        dm = {g: float(rng.normal(0, 1)) for g in pa.REGIONS}
        sessions.append({"row": row, "age": 30.0 + row / 5, "model": "ABC"[row % 3], **dm})
        d = tmp_path / f"simon_r{row}"
        d.mkdir()
        rec = {"view": "v", "status": "ok"}
        for k, m in enumerate(methods):
            rec[m + "_C"] = {"face": {"regions_median_signed": {g: -dm[g] * k / 3 + float(rng.normal(0, .3))
                                                                for g in pa.REGIONS}}}
        json.dump([rec], open(d / "eval_x.json", "w"))
    return sessions


def test_h8_bootstrap_is_fast_and_unchanged_on_50_sessions(tmp_path):
    """Regression 2026-11-09: the H8 bootstraps rebuilt rows (longitudinal) and session pairs (within-scanner) by
    scanning everything per draw; analysis-v4 (49 sessions, ~30 methods, 2000 draws) did not finish in hours. The
    grouped versions must give the old estimator's CIs on the same draws, and run in seconds."""
    import time
    sessions = _h8_fixture(tmp_path)
    pa.N_BOOT = 300
    t0 = time.perf_counter()
    lo = pa.longitudinal(str(tmp_path), sessions, np.random.default_rng(11))
    ws = pa.longitudinal_within_scanner(str(tmp_path), sessions, np.random.default_rng(12))
    assert time.perf_counter() - t0 < 20

    # reference: the old per-draw rebuilds, same seeds, so the same draws
    dm = {f"simon_r{r['row']}": r for r in sessions}
    per = pa.session_signed(str(tmp_path), "simon_r", dm)
    all_s = sorted({s for sc in per.values() for s in sc})
    rng = np.random.default_rng(11)
    picks = [rng.choice(all_s, len(all_s)) for _ in range(pa.N_BOOT)]
    for m, e in per.items():
        rows = [(s, g, e[s][g], dm[s][g]) for s in sorted(e) for g in pa.REGIONS if g in e[s]]

        def fit(rs):
            X = np.c_[[r[3] for r in rs], [[r[1] == g for g in pa.REGIONS] for r in rs]].astype(float)
            return float(np.linalg.lstsq(X, np.array([r[2] for r in rs]), rcond=None)[0][0])
        b = [fit([r for p in pk for r in rows if r[0] == p]) for pk in picks]
        assert np.allclose(lo[m]["b_ci95"], [np.quantile(b, .025), np.quantile(b, .975)], atol=1e-9)
    rng = np.random.default_rng(12)
    picks = [rng.choice(all_s, len(all_s)) for _ in range(pa.N_BOOT)]
    model = {s: dm[s]["model"] for s in all_s}
    for m, e in per.items():
        bt = []
        for pk in picks:
            ss = sorted(set(pk))
            pr = [(dm[t][g] - dm[s][g], e[t][g] - e[s][g]) for i, s in enumerate(ss) for t in ss[i + 1:]
                  if model[s] == model[t] for g in pa.REGIONS]
            x, y = np.array([p[0] for p in pr]), np.array([p[1] for p in pr])
            bt.append(float(x @ y / (x @ x)))
        assert np.allclose(ws[m]["b_ci95"], [np.quantile(bt, .025), np.quantile(bt, .975)], atol=1e-9)
