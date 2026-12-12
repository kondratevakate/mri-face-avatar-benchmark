"""Paper analysis on result JSONs only (no images, no meshes): items 1-4 of the PI's plan (HANDOFF, 2026-11-08).

Usage: python paper_analysis.py SIMON_AGEING_JSON MYC_AGEING_JSON EVAL_ROOT OUT_DIR SEED [LONG_ROOT]
       python paper_analysis.py --replot OUT_DIR   (redraw figures from OUT_DIR/paper_analysis.json)
  SIMON_AGEING_JSON  ageing_delta.json of SIMON sessions vs the reference (rows with age, scanner model, regions)
  MYC_AGEING_JSON    ageing_delta.json of MyConnectome sessions (no-ageing control, one scanner)
  EVAL_ROOT          folder with <scan>/eval*.json (one dir per scan)
  OUT_DIR            tables (csv/json) and figures (png, numbers only, no faces)
  SEED               bootstrap/permutation seed (the paper uses 20261108)
  LONG_ROOT          folder with simon_r*/ and myc_ses-*/ evaluated on one common view set, for H8 and the
                     MyConnectome session noise; when omitted these two use EVAL_ROOT

Standard methods only (the PI: no methods of our own):
  1. scanner error: OLS d = beta*age + scanner (fixed effect); sigma_w = residual SD, sigma_scan = SD of the
     scanner effects of scanners with >= 2 sessions.
  2. ageing: beta from (a) the fixed-effect model, CI by bootstrap of sessions within scanner, p by permutation of
     ages within scanner; (b) ComBat (neuroCombat, age as covariate, batches with >= 2 sessions), then OLS.
  3. avatars: level C face-masked median |d| per view, median over views per scan, median over scans; CI by
     bootstrap over scans; mean-face controls paired by view.
  4. avatar regional error relative to the ageing change per decade and to sigma_w.
"""
import glob
import json
import os
import sys

import numpy as np

REGIONS = ["forehead", "temples", "periorbital", "nose", "cheeks", "lips", "chin"]
N_BOOT = 2000


# ---------------------------------------------------------------- MRI: scanner error and ageing
def load_sessions(path):
    rows = [r for r in json.load(open(path)) if r.get("status") == "ok"]

    def val(x):  # NaN (region outside the field of view) is missing, not a number
        return float(x) if x is not None and np.isfinite(x) else None
    return [{"row": r["row"], "age": r.get("age"), "model": r.get("model") or "unknown",
             **{g: val(r["regions_median_mm"].get(g)) for g in REGIONS}} for r in rows]


def design(age, model):
    """[age, one-hot scanner] (no intercept: each scanner has its own level)."""
    levels = sorted(set(model))
    X = np.c_[np.asarray(age, float), np.array([[m == lv for lv in levels] for m in model], float)]
    return X, levels


def fit_fe(y, age, model):
    """OLS with scanner fixed effects. Returns beta (per year), scanner levels, residual SD (sigma_w)."""
    X, levels = design(age, model)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    return float(coef[0]), dict(zip(levels, coef[1:])), float(np.sqrt((res ** 2).sum() / dof))


def within_scanner_index(model):
    groups = {}
    for i, m in enumerate(model):
        groups.setdefault(m, []).append(i)
    return groups


def scanner_and_ageing(sessions, rng):
    """Per region: beta per decade with bootstrap CI and permutation p, sigma_w, sigma_scan, n."""
    out = {}
    for g in REGIONS:
        s = [r for r in sessions if r[g] is not None and r["age"] is not None]
        y = np.array([r[g] for r in s], float)
        age = np.array([r["age"] for r in s], float)
        model = [r["model"] for r in s]
        beta, lev, sw = fit_fe(y, age, model)
        grp = within_scanner_index(model)
        multi = [m for m, ix in grp.items() if len(ix) >= 2]
        sscan = float(np.std([lev[m] + beta * age[grp[m]].mean() for m in multi], ddof=1)) if len(multi) > 2 else None
        boots, perms = [], []
        for _ in range(N_BOOT):
            ix = np.concatenate([rng.choice(v, len(v)) for v in grp.values()])
            boots.append(fit_fe(y[ix], age[ix], [model[i] for i in ix])[0])
            a = age.copy()
            for v in grp.values():
                a[v] = rng.permutation(a[v])
            perms.append(fit_fe(y, a, model)[0])
        perms = np.abs(perms)
        out[g] = {"n": len(y), "n_scanners": len(grp), "n_scanners_multi": len(multi),
                  "beta_mm_per_decade": 10 * beta,
                  "beta_ci95": [10 * float(np.quantile(boots, 0.025)), 10 * float(np.quantile(boots, 0.975))],
                  "beta_perm_p": float((1 + (perms >= abs(beta)).sum()) / (1 + len(perms))),
                  "sigma_w_mm": sw, "sigma_scan_mm": sscan,
                  "within_scanner_age_span_y": {m: float(np.ptp(age[ix])) for m, ix in grp.items() if len(ix) >= 2}}
    return out


def combat_beta(sessions):
    """ComBat harmonisation (neuroCombat) of the 7 regional values, batch = scanner (>= 2 sessions), age kept as a
    continuous covariate; then OLS beta per decade on the harmonised values."""
    import pandas as pd
    from neuroCombat import neuroCombat
    grp = within_scanner_index([r["model"] for r in sessions])
    keep = [r for r in sessions if len(grp[r["model"]]) >= 2 and r["age"] is not None
            and all(r[g] is not None for g in REGIONS)]
    dat = np.array([[r[g] for r in keep] for g in REGIONS], float)
    cov = pd.DataFrame({"batch": [r["model"] for r in keep], "age": [r["age"] for r in keep]})
    h = neuroCombat(dat=dat, covars=cov, batch_col="batch", continuous_cols=["age"])["data"]
    age = cov["age"].to_numpy(float)
    A = np.c_[age, np.ones_like(age)]
    return {g: {"n": len(keep), "beta_mm_per_decade": 10 * float(np.linalg.lstsq(A, h[i], rcond=None)[0][0]),
                "sd_after_combat_mm": float(np.std(h[i] - A @ np.linalg.lstsq(A, h[i], rcond=None)[0], ddof=2))}
            for i, g in enumerate(REGIONS)}


def no_ageing_control(sessions):
    """MyConnectome: one scanner, short span; spread of the regional values = sigma_w of the second person."""
    return {g: {"n": int(sum(r[g] is not None for r in sessions)),
                "sd_mm": float(np.std([r[g] for r in sessions if r[g] is not None], ddof=1)),
                "median_mm": float(np.median([r[g] for r in sessions if r[g] is not None]))} for g in REGIONS}


# ---------------------------------------------------------------- avatars
SPARSE = {}  # model -> ok views with too few predicted points in the face mask to score (reported in the output)


def load_eval(eval_root):
    """{(scan, model): [row dict per view with level-C face metrics]} from every eval*.json under eval_root."""
    out = {}
    for f in sorted(glob.glob(os.path.join(eval_root, "*", "eval*.json"))):
        scan = os.path.basename(os.path.dirname(f))
        for r in json.load(open(f)):
            if r.get("status") != "ok":
                continue
            for k, v in r.items():
                if k.endswith("_C") and isinstance(v, dict) and "face" in v:
                    model = k[:-2]
                    if os.path.basename(f) == "eval_mb05.json":
                        model += "_mb05"
                    if "median_abs" not in v["face"]:  # <= 50 predicted points in the face mask: counted, not scored
                        SPARSE[model] = SPARSE.get(model, 0) + 1
                        continue
                    out.setdefault((scan, model), []).append({"view": r["view"], "kind": r["kind"], "yaw": r["yaw"],
                                                              "pitch": r["pitch"], "f": r["f_equiv_mm"], **v["face"]})
    return out


def method_table(ev, rng, kind="grid"):
    """Per model: median over scans of the per-scan median |d| (level C, face mask); CI by bootstrap over scans."""
    models = sorted({m for _, m in ev})
    tab = {}
    for m in models:
        per = {s: np.median([r["median_abs"] for r in rows if r["kind"] == kind])
               for (s, mm), rows in ev.items() if mm == m and any(r["kind"] == kind for r in rows)}
        if not per:
            continue
        v = np.array(list(per.values()))
        b = [np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)]
        reg = {g: float(np.nanmedian([np.median([r["regions_median_abs"].get(g) for r in rows if r["kind"] == kind
                                                 and r["regions_median_abs"].get(g) is not None] or [np.nan])
                                      for (s, mm), rows in ev.items() if mm == m]))
               for g in REGIONS}
        comp = [np.median([r["completeness_frac_within"] for r in rows if r["kind"] == kind])
                for (s, mm), rows in ev.items() if mm == m]
        tab[m] = {"n_scans": len(v), "scans": sorted(per), "median_abs_mm": float(np.median(v)),
                  "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
                  "completeness_within_2mm": float(np.median(comp)), "regions_median_abs_mm": reg}
    return tab


FLAME_METHODS = ("deca", "mica", "smirk", "gagavatar")
CONTROL = {"tddfa": "meanface", "uika": "uika_mean", "lam": "lam_mean", "flexavatar": "flexavatar_mean",
           # FLAME methods: zero shape code, same expression/pose/camera; with and without eyeballs, each against
           # the control with the same eyeball removal (2026-11-09; the PI: eyeballs removed is primary)
           **{m: m + "_mean" for m in FLAME_METHODS},
           **{m + "_noeye": m + "_mean_noeye" for m in FLAME_METHODS}}


def vs_control(ev, rng):
    """H3: method minus its own mean-face control, paired by scan and view; CI by bootstrap over scans."""
    out = {}
    for m, c in CONTROL.items():
        diffs = {}
        for (s, mm), rows in ev.items():
            if mm != m or (s, c) not in ev:
                continue
            cr = {r["view"]: r["median_abs"] for r in ev[(s, c)]}
            d = [r["median_abs"] - cr[r["view"]] for r in rows if r["view"] in cr and r["kind"] == "grid"]
            if d:
                diffs[s] = float(np.median(d))
        if not diffs:
            continue
        v = np.array(list(diffs.values()))
        b = [np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)]
        out[m] = {"control": c, "n_scans": len(v), "median_diff_mm": float(np.median(v)),
                  "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}
    return out


def focal_curve(ev):
    """Dolly zoom (frontal, same eye-mouth size in the image): median |d| per model and focal length."""
    out = {}
    for (s, m), rows in ev.items():
        for r in rows:
            if r["kind"] == "dolly":
                out.setdefault(m, {}).setdefault(int(r["f"]), []).append(r["median_abs"])
    return {m: {f: float(np.median(v)) for f, v in sorted(d.items())} for m, d in out.items()}


def dolly_distances(eval_root):
    """Median camera-to-face distance (cm) of each dolly focal length over the scans' meta.json."""
    d = {}
    for f in glob.glob(os.path.join(eval_root, "*", "meta.json")):
        for v in json.load(open(f)).get("views", []):
            if v.get("kind") == "dolly" and "dist_mm" in v:
                d.setdefault(int(v["f_equiv_mm"]), []).append(v["dist_mm"] / 10)
    return {f: float(np.median(x)) for f, x in sorted(d.items())}


DIST = None  # set in main from the scans' meta.json
SELFIE_CM = 30.48  # Ward et al. 2018, JAMA Facial Plast Surg 20:333, doi 10.1001/jamafacial.2018.0009 (12 inches)


def ageing_bound(m):
    """Largest plausible |ageing change| per decade: the 95% CI end farthest from 0 (a point estimate near 0 would
    inflate the ratio; dividing by the bound makes every ratio a conservative 'at least')."""
    return max(abs(m["beta_ci95"][0]), abs(m["beta_ci95"][1]))


def relative_to_ageing(tab, mri):
    """Avatar regional error divided by the ageing change per decade (upper CI bound) and by sigma_w."""
    return {m: {g: {"avatar_mm": t["regions_median_abs_mm"][g],
                    "ageing_bound_mm_per_decade": ageing_bound(mri[g]),
                    "x_ageing_per_decade_at_least": t["regions_median_abs_mm"][g] / ageing_bound(mri[g]),
                    "x_sigma_w": t["regions_median_abs_mm"][g] / mri[g]["sigma_w_mm"]} for g in REGIONS}
            for m, t in tab.items()}


LABEL = {"tddfa": "3DDFA_V2", "meanface": "3DDFA template (mean face)", "tddfa_mb05": "3DDFA_V2 (MobileNet 0.5)",
         "meanface_mb05": "3DDFA template (MobileNet 0.5)", "mediapipe": "MediaPipe", "deca": "DECA", "mica": "MICA",
         "smirk": "SMIRK", "gagavatar": "GAGAvatar", "gagavatar_mean": "GAGAvatar template (mean FLAME)",
         "uika": "UIKA", "uika_mean": "UIKA template", "uika_op05": "UIKA (opacity>=0.5)", "lam": "LAM-20K",
         "lam_mean": "LAM-20K template", "lam_op05": "LAM-20K (opacity>=0.5)", "flexavatar": "FlexAvatar",
         "flexavatar_mean": "FlexAvatar template", "flexavatar_op05": "FlexAvatar (opacity>=0.5)",
         "deca_noeye": "DECA, eyeballs removed", "mica_noeye": "MICA, eyeballs removed",
         "smirk_noeye": "SMIRK, eyeballs removed", "gagavatar_noeye": "GAGAvatar, eyeballs removed"}
# 2026-11-09 (the PI): for FLAME methods "eyeballs removed" is the primary result, so it carries the plain name and the
# FLAME eyeballs (behind closed MRI lids) are the named sensitivity variant.
for _m, _n in (("deca", "DECA"), ("mica", "MICA"), ("smirk", "SMIRK"), ("gagavatar", "GAGAvatar")):
    LABEL[_m + "_noeye"] = _n
    LABEL[_m] = _n + ", with FLAME eyeballs"
    LABEL[_m + "_mean_noeye"] = _n + " template (mean FLAME)"
    LABEL[_m + "_mean"] = _n + " template (mean FLAME), with eyeballs"


def label(m):
    return LABEL.get(m, m)


FRONTAL = "grid_y+000_p+00_f050"  # the H8 readout view of the protocol ("frontal one-shot geometry")


def use_rows(rows, view):
    """Rows of one eval file for H8. view=None: all views, but a file with budget-filtered views is skipped (its
    median would rest on fewer views than the others); view=name: that view only."""
    if view is None:
        return [] if any(r.get("status") == "not_run_filtered" for r in rows) else rows
    return [r for r in rows if r.get("view") == view]


def longitudinal(eval_root, sessions, rng, prefix="simon_r", view=None):
    """H8 on SIMON sessions. Per session s, method m, region g: e = median over views of the level-C signed regional
    error (avatar minus that session's MRI skin); dMRI = the session's MRI skin displacement from the reference
    (ageing_delta regions). Model, regions pooled with region fixed effects: e = region + b * dMRI.
    b = -1: the avatar does not follow the change (it stays at its own shape); b = 0: it follows it fully.
    Change seen by the avatar = (1 + b) * dMRI. CI by bootstrap over sessions. Each method is also compared with its
    mean-face control (CONTROL) on the same bootstrap draws: b_method - b_control > 0 means the avatar follows the
    change more than a shape that cannot change at all."""
    dm = {f"{prefix}{r['row']}": r for r in sessions}
    per = {}
    for f in sorted(glob.glob(os.path.join(eval_root, f"{prefix}*", "eval*.json"))):
        scan = os.path.basename(os.path.dirname(f))
        if scan not in dm:
            continue
        for r in use_rows(json.load(open(f)), view):
            if r.get("status") != "ok":
                continue
            for k, v in r.items():
                sg = v.get("face", {}).get("regions_median_signed") if k.endswith("_C") and isinstance(v, dict) else None
                if sg:
                    m = k[:-2] + ("_mb05" if os.path.basename(f) == "eval_mb05.json" else "")
                    for g in REGIONS:
                        if sg.get(g) is not None:
                            per.setdefault(m, {}).setdefault(scan, {}).setdefault(g, []).append(sg[g])
    out, boots_by = {}, {}
    all_s = sorted({s for scans in per.values() for s in scans})
    picks = [rng.choice(all_s, len(all_s)) for _ in range(N_BOOT)]  # shared: controls are compared on the same draws
    for m, scans in per.items():
        rows = [(s, g, float(np.median(v)), dm[s][g]) for s, d in scans.items() for g, v in d.items()
                if dm[s][g] is not None]
        if len({r[0] for r in rows}) < 4:
            out[m] = {"status": f"only {len({r[0] for r in rows})} sessions"}
            continue

        def fit(rs):
            X = np.c_[[r[3] for r in rs], [[r[1] == g for g in REGIONS] for r in rs]].astype(float)
            return float(np.linalg.lstsq(X, np.array([r[2] for r in rs]), rcond=None)[0][0])
        b = fit(rows)
        ss = sorted({r[0] for r in rows})
        by_s = {}
        for r in rows:  # grouped once: the bootstrap below is linear in sessions, not sessions x rows
            by_s.setdefault(r[0], []).append(r)
        boots = []
        for pick in picks:
            rs = [r for p in pick for r in by_s.get(p, ())]
            boots.append(fit(rs) if len({r[0] for r in rs}) >= 2 else np.nan)
        boots_by[m] = np.array(boots)
        boots = [x for x in boots if np.isfinite(x)]
        out[m] = {"n_sessions": len(ss), "n_points": len(rows), "b": b,
                  "b_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                  "fraction_of_change_seen": 1 + b,
                  "dmri_range_mm": [float(min(r[3] for r in rows)), float(max(r[3] for r in rows))]}
    # Level-C similarity placement absorbs part of any change, so a frozen shape does not give b = -1 exactly; the
    # method's own mean face under the same placement is the frozen reference. Paired difference, same draws.
    for m, c in CONTROL.items():
        if "b" in out.get(m, {}) and "b" in out.get(c, {}):
            d = boots_by[m] - boots_by[c]
            d = d[np.isfinite(d)]
            out[m]["vs_" + c] = {"b_minus_control": out[m]["b"] - out[c]["b"],
                                 "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
    return out


def session_signed(eval_root, prefix, keep, view=None):
    """method -> session -> region -> median over views of the level-C signed regional error."""
    per = {}
    for f in sorted(glob.glob(os.path.join(eval_root, f"{prefix}*", "eval*.json"))):
        scan = os.path.basename(os.path.dirname(f))
        if scan not in keep:
            continue
        for r in use_rows(json.load(open(f)), view):
            if r.get("status") != "ok":
                continue
            for k, v in r.items():
                sg = v.get("face", {}).get("regions_median_signed") if k.endswith("_C") and isinstance(v, dict) else None
                if sg:
                    m = k[:-2] + ("_mb05" if os.path.basename(f) == "eval_mb05.json" else "")
                    for g in REGIONS:
                        if sg.get(g) is not None:
                            per.setdefault(m, {}).setdefault(scan, {}).setdefault(g, []).append(sg[g])
    return {m: {s: {g: float(np.median(v)) for g, v in d.items()} for s, d in sc.items()} for m, sc in per.items()}


def longitudinal_within_scanner(eval_root, sessions, rng, prefix="simon_r", view=None):
    """H8 variant (c), amendment A1 (2026-11-09): only pairs of sessions on the same scanner model, so no scanner
    offset enters the change. Per pair (s, t) and region g: x = dMRI_t - dMRI_s, y = e_t - e_s (avatar error change);
    y = b * x, regions pooled (the pair difference removes region and person effects). b as in longitudinal().
    Bootstrap: resample sessions, rebuild the same-scanner pairs among the drawn sessions (draws shared by all
    methods, so each method is compared with its mean-face control on the same draws)."""
    dm = {f"{prefix}{r['row']}": r for r in sessions}
    per = session_signed(eval_root, prefix, dm, view)
    all_s = sorted({s for sc in per.values() for s in sc})
    model = {s: dm[s].get("model", "") for s in all_s}
    picks = [rng.choice(all_s, len(all_s)) for _ in range(N_BOOT)]

    def pairs(ss, e):
        ss = sorted(set(ss) & set(e))
        out = []
        for i, s in enumerate(ss):
            for t in ss[i + 1:]:
                if model[s] not in ("", "unknown") and model[s] == model[t]:
                    for g in REGIONS:
                        if g in e[s] and g in e[t] and dm[s][g] is not None and dm[t][g] is not None:
                            out.append((dm[t][g] - dm[s][g], e[t][g] - e[s][g]))
        return out

    def fit(pr):
        x, y = np.array([p[0] for p in pr]), np.array([p[1] for p in pr])
        return float((x @ y) / (x @ x)) if len(pr) >= 7 and (x @ x) > 0 else np.nan

    def boot_fits(e):
        """fit(pairs(pick, e)) for every pick, from per-session-pair sums computed once (the per-draw pair rebuild
        was quadratic in sessions per draw). Same estimator; only the float summation order differs."""
        ix = {s: i for i, s in enumerate(all_s)}
        I, J, XY, XX, NP = [], [], [], [], []
        ss = sorted(set(all_s) & set(e))
        for a, s in enumerate(ss):
            for t in ss[a + 1:]:
                pr = pairs([s, t], e)
                if pr:
                    x, y = np.array([p[0] for p in pr]), np.array([p[1] for p in pr])
                    I.append(ix[s]); J.append(ix[t]); XY.append(x @ y); XX.append(x @ x); NP.append(len(pr))
        I, J, XY, XX, NP = map(np.array, (I, J, XY, XX, NP))
        res = []
        for p in picks:
            u = np.zeros(len(all_s), bool)
            u[[ix[s] for s in p]] = True
            sel = u[I] & u[J] if len(I) else np.zeros(0, bool)
            sxx = XX[sel].sum() if len(I) else 0.0
            res.append(float(XY[sel].sum() / sxx) if len(I) and NP[sel].sum() >= 7 and sxx > 0 else np.nan)
        return np.array(res)

    out, boots_by = {}, {}
    for m, e in per.items():
        pr = pairs(all_s, e)
        n_pairs = len(pr) // max(1, len(REGIONS))
        if len(pr) < 7:
            out[m] = {"status": f"only {len(pr)} same-scanner region pairs"}
            continue
        b = fit(pr)
        boots_by[m] = boot_fits(e)
        bt = boots_by[m][np.isfinite(boots_by[m])]
        out[m] = {"n_session_pairs_approx": n_pairs, "n_points": len(pr), "b": b,
                  "b_ci95": [float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))],
                  "scanner_models": sorted({model[s] for s in e if s in model})}
    for m, c in CONTROL.items():
        if "b" in out.get(m, {}) and "b" in out.get(c, {}):
            d = boots_by[m] - boots_by[c]
            d = d[np.isfinite(d)]
            out[m]["vs_" + c] = {"b_minus_control": out[m]["b"] - out[c]["b"],
                                 "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
    return out


def between_session_noise(eval_root, prefix="myc_ses-"):
    """No-ageing control: MyConnectome sessions (one person, one scanner, ~1.5 years). Per method and region, the SD
    over sessions of the signed regional error (median over views) = the avatar's own session-to-session noise,
    to compare with the MRI sigma_w."""
    per = {}
    for f in sorted(glob.glob(os.path.join(eval_root, f"{prefix}*", "eval*.json"))):
        scan = os.path.basename(os.path.dirname(f))
        for r in json.load(open(f)):
            if r.get("status") != "ok":
                continue
            for k, v in r.items():
                sg = v.get("face", {}).get("regions_median_signed") if k.endswith("_C") and isinstance(v, dict) else None
                if sg:
                    m = k[:-2] + ("_mb05" if os.path.basename(f) == "eval_mb05.json" else "")
                    for g in REGIONS:
                        if sg.get(g) is not None:
                            per.setdefault(m, {}).setdefault(g, {}).setdefault(scan, []).append(sg[g])
    out = {}
    for m, regs in per.items():
        sd = {g: float(np.std([np.median(v) for v in d.values()], ddof=1)) for g, d in regs.items() if len(d) >= 3}
        if sd:
            out[m] = {"n_sessions": max(len(d) for d in regs.values()), "sd_by_region_mm": sd,
                      "median_sd_mm": float(np.median(list(sd.values())))}
    return out


# ---------------------------------------------------------------- figures (numbers only)
# One style for every panel. Colour = method family (validated categorical slots 1-3, all-pairs CVD safe), marker =
# method, fill = variant (filled: as run; open: the method's own template/mean face; pale: sensitivity variant).
# Violet = ageing everywhere (bars in A, colour scale in C); grey = MRI scanner noise everywhere.
FAMILY = {"tddfa": "mesh", "meanface": "mesh", "mediapipe": "mesh",
          "deca": "flame", "mica": "flame", "smirk": "flame",
          "gagavatar": "gauss", "lam": "gauss", "uika": "gauss", "flexavatar": "gauss"}
FAMILY_STYLE = {"mesh": ("#2a78d6", "non-FLAME mesh regressors"), "flame": ("#1baf7a", "FLAME regressors"),
                "gauss": ("#eb6834", "Gaussian head avatars")}
MARKER = {"tddfa": "o", "meanface": "o", "mediapipe": "s", "deca": "D", "mica": "^", "smirk": "v",
          "gagavatar": "o", "lam": "s", "uika": "D", "flexavatar": "^"}
AGEING = "#6250d6"
NOISE = ("#52514e", "#a8a7a1")
INK, INK2 = "#0b0b0b", "#52514e"


def base_method(m):
    for s in ("_noeye", "_mean", "_op05", "_mb05"):
        m = m.replace(s, "")
    return m


def variant(m):
    """run / template / sensitivity. FLAME methods: eyeballs removed is the primary run (2026-11-09), the version
    with FLAME eyeballs is sensitivity; their mean-face controls are templates either way."""
    if m.startswith("meanface") or m.endswith("_mean") or m.endswith("_mean_noeye"):
        return "template"
    if base_method(m) in FLAME_METHODS:
        return "run" if m.endswith("_noeye") else "sensitivity"
    return "sensitivity" if m.endswith(("_op05", "_mb05")) else "run"


def _style(plt):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False,
                         "font.family": "DejaVu Sans"})


def _marker_kw(m):
    c = FAMILY_STYLE[FAMILY[base_method(m)]][0]
    v = variant(m)
    return dict(marker=MARKER[base_method(m)], color=c, mfc="white" if v == "template" else c, mec=c, ms=5.5,
                mew=1.2, alpha=0.45 if v == "sensitivity" else 1.0)


def panel_mri(ax, mri):
    x = np.arange(len(REGIONS))
    sw = [mri[g]["sigma_w_mm"] for g in REGIONS]
    ss = [mri[g]["sigma_scan_mm"] or 0 for g in REGIONS]
    bb = [abs(mri[g]["beta_mm_per_decade"]) for g in REGIONS]
    for i, (vals, lab, c) in enumerate([(sw, "same-scanner noise (SD)", NOISE[0]),
                                        (ss, "between-scanner offset (SD)", NOISE[1]),
                                        (bb, "ageing change per 10 years (|slope|)", AGEING)]):
        ax.bar(x + (i - 1) * 0.27, vals, 0.25, label=lab, color=c)
    ax.set_xticks(x, REGIONS)
    ax.set_ylabel("mm")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    ax.set_title("A   MRI (SIMON): scanner noise and ageing of the skin surface, per face region")
    return float(np.median(sw))


def panel_methods(ax, tab, noise):
    from matplotlib.lines import Line2D
    order = sorted(tab, key=lambda m: tab[m]["median_abs_mm"])
    for i, m in enumerate(order):
        lo, hi = tab[m]["ci95"]
        kw = _marker_kw(m)
        ax.plot([lo, hi], [i, i], color=kw["color"], lw=1.2, alpha=kw["alpha"], solid_capstyle="round")
        ax.plot([tab[m]["median_abs_mm"]], [i], ls="", **kw)
    ax.set_yticks(range(len(order)), [f"{label(m)}  (n={tab[m]['n_scans']})" for m in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.axvline(noise, ls="--", color=NOISE[0], lw=1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlim(left=0)
    ax.set_xlabel("face error, median |d| (mm), best similarity fit; bar = 95% CI over scans")
    h = [Line2D([], [], marker="s", ls="", color=c, ms=7, label=lab) for c, lab in FAMILY_STYLE.values()]
    h += [Line2D([], [], marker="o", ls="", color=INK2, mfc=INK2, label="as run"),
          Line2D([], [], marker="o", ls="", color=INK2, mfc="white", label="method's own template (mean face)"),
          Line2D([], [], marker="o", ls="", color=INK2, alpha=0.45, label="sensitivity variant"),
          Line2D([], [], ls="--", color=NOISE[0], label="MRI same-scanner noise\n(median over regions)")]
    ax.legend(handles=h, loc="lower right")
    ax.set_title("B   Avatar error on one scan (n = scans)")
    return order


def panel_vs_ageing(ax, fig, order, rel, mri):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ms = [m for m in order if variant(m) != "template" and not m.endswith(("_op05", "_mb05"))]
    ms = ms[::-1]  # worst on top, best at the bottom, as in panel B
    M = np.array([[rel[m][g]["x_ageing_per_decade_at_least"] for g in REGIONS] for m in ms])
    cmap = LinearSegmentedColormap.from_list("ageing", ["#ffffff", "#c9c3f2", AGEING, "#231a6b"])
    im = ax.imshow(M, cmap=cmap, norm=LogNorm(vmin=0.5, vmax=20), aspect="auto")
    for i in range(len(ms)):
        for j in range(len(REGIONS)):
            ax.text(j, i, f"{M[i, j]:.1f}x", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 4 else INK)
    for i, m in enumerate(ms):  # the method's marker beside each row ties the rows to panels B and D
        ax.plot([-0.8], [i], ls="", clip_on=False, **_marker_kw(m))
    ax.set_xticks(range(len(REGIONS)), [f"{g}\n{ageing_bound(mri[g]):.1f} mm" for g in REGIONS])
    ax.set_xlabel("face region, with the largest plausible ageing change per 10 years (SIMON, 95% CI bound)")
    ax.set_yticks(range(len(ms)), [label(m) for m in ms])
    ax.tick_params(axis="y", pad=16, length=0)
    ax.tick_params(axis="x", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0.5, 1, 2, 5, 10, 20])
    cb.ax.set_yticklabels(["0.5x", "1x", "2x", "5x", "10x", "20x"])
    cb.outline.set_visible(False)
    cb.set_label("avatar error / largest plausible 10-year ageing change")
    ax.set_title("C   Avatar error relative to 10 years of ageing (lower bound; 1x = a decade of ageing)")
    return ms[::-1]


def panel_selfie(ax, ms, focal):
    import matplotlib
    from matplotlib.lines import Line2D
    dist = {int(k): v for k, v in (DIST or {}).items()}
    h = []
    for m in [m for m in ms if variant(m) == "run"]:
        fm = {int(k): v for k, v in focal.get(m, {}).items()}
        if len(fm) > 1 and all(k in dist for k in fm):
            f = sorted(fm)
            kw = _marker_kw(m)
            ax.plot([dist[k] for k in f], [fm[k] for k in f], lw=1.4, **kw)
            h.append(Line2D([], [], lw=1.4, label=label(m), **kw))
    ax.axvline(SELFIE_CM, color=NOISE[0], ls=":", lw=1)
    h.append(Line2D([], [], color=NOISE[0], ls=":", label=f"selfie at arm's length\n({SELFIE_CM:.0f} cm, Ward 2018)"))
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([dist[k] for k in sorted(dist)], [f"{dist[k]:.0f} cm\n(f{k})" for k in sorted(dist)])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("camera distance, frontal view, face the same size in the image")
    ax.set_ylabel("face error, median |d| (mm)")
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4)
    ax.set_title("D   Phone-selfie distance vs portrait distance (extra)")


def figures(out_dir, mri, tab, rel, focal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)

    def single(name, size):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        return fig, ax, lambda: (fig.savefig(os.path.join(out_dir, name), dpi=200), plt.close(fig))

    fig, ax, save = single("fig_mri_noise_vs_ageing.png", (7.5, 3.2))
    noise = panel_mri(ax, mri)
    save()
    fig, ax, save = single("fig_methods_level_c.png", (7.5, 0.24 * len(tab) + 1.4))
    order = panel_methods(ax, tab, noise)
    save()
    fig, ax, save = single("fig_avatar_error_vs_ageing.png", (7.5, 0.34 * len(tab) + 0.6))
    ms = panel_vs_ageing(ax, fig, order, rel, mri)
    save()
    fig, ax, save = single("fig_focal_length.png", (7.5, 4.4))
    panel_selfie(ax, ms, focal)
    save()

    # one-page summary drawn natively (not pasted PNGs), so fonts and scales match across panels
    fig = plt.figure(figsize=(15, 11.5), layout="constrained")
    left, right = fig.subfigures(1, 2, wspace=0.04)
    a, c = left.subplots(2, 1, height_ratios=[0.6, 1.6])
    b, d = right.subplots(2, 1, height_ratios=[1.45, 1.0])
    panel_mri(a, mri)
    panel_methods(b, tab, noise)
    panel_vs_ageing(c, left, order, rel, mri)
    panel_selfie(d, ms, focal)
    fig.savefig(os.path.join(out_dir, "fig_summary.png"), dpi=200)
    plt.close(fig)


def replot(out_dir):
    """Redraw all figures from OUT_DIR/paper_analysis.json without recomputing (same numbers, style only)."""
    global DIST
    r = json.load(open(os.path.join(out_dir, "paper_analysis.json")))
    DIST = r["dolly_distance_cm"]
    figures(out_dir, r["simon_fixed_effect"], r["methods_level_c"], r["avatar_vs_ageing"], r["focal_length"])


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--replot":
        return replot(sys.argv[2])
    affine = None
    if "--affine" in sys.argv:  # A1 (b): ageing_delta.json of the same sessions with --cranium-model affine
        i = sys.argv.index("--affine")
        affine = sys.argv[i + 1]
        sys.argv = sys.argv[:i] + sys.argv[i + 2:]
    if len(sys.argv) not in (6, 7):
        raise SystemExit(__doc__)
    simon, myc, eval_root, out = sys.argv[1:5]
    rng = np.random.default_rng(int(sys.argv[5]))  # explicit seed, no silent default
    long_root = sys.argv[6] if len(sys.argv) == 7 else eval_root
    os.makedirs(out, exist_ok=True)
    s = load_sessions(simon)
    mri = scanner_and_ageing(s, rng)
    res = {"simon_fixed_effect": mri, "simon_combat": combat_beta(s), "myconnectome_no_ageing": no_ageing_control(
        load_sessions(myc))}
    ev = load_eval(eval_root)
    res["methods_level_c"] = method_table(ev, rng)
    res["views_too_sparse_in_mask"] = dict(SPARSE)
    res["h3_vs_mean_face"] = vs_control(ev, rng)
    res["focal_length"] = focal_curve(ev)
    global DIST
    DIST = res["dolly_distance_cm"] = dolly_distances(eval_root)
    res["avatar_vs_ageing"] = relative_to_ageing(res["methods_level_c"], mri)
    res["h8_longitudinal"] = longitudinal(long_root, s, rng)
    res["myconnectome_avatar_session_noise"] = between_session_noise(long_root)
    # A1 variants (2026-11-09), computed after everything above so the earlier draws are unchanged:
    # (c) same-scanner pairs only; (b) the same H8 model on the affine-cranium MRI change
    res["h8_within_scanner"] = longitudinal_within_scanner(long_root, s, rng)
    # protocol readout: the frontal view only (all 50 sessions have it; the 9-view rows above use only sessions with
    # every view evaluated)
    res["h8_longitudinal_frontal"] = longitudinal(long_root, s, rng, view=FRONTAL)
    res["h8_within_scanner_frontal"] = longitudinal_within_scanner(long_root, s, rng, view=FRONTAL)
    if affine:
        sa = load_sessions(affine)
        res["h8_longitudinal_affine"] = longitudinal(long_root, sa, rng)
        res["h8_within_scanner_affine"] = longitudinal_within_scanner(long_root, sa, rng)
        res["h8_longitudinal_frontal_affine"] = longitudinal(long_root, sa, rng, view=FRONTAL)
        res["h8_within_scanner_frontal_affine"] = longitudinal_within_scanner(long_root, sa, rng, view=FRONTAL)
    res["roots"] = {"methods": os.path.basename(os.path.normpath(eval_root)),
                    "longitudinal": os.path.basename(os.path.normpath(long_root)),
                    "affine_sessions": os.path.basename(os.path.dirname(affine)) if affine else None}
    json.dump(res, open(os.path.join(out, "paper_analysis.json"), "w"), indent=1)
    figures(out, mri, res["methods_level_c"], res["avatar_vs_ageing"], res["focal_length"])
    print(json.dumps({"sessions": len(s), "models": len(res["methods_level_c"]), "out": out}))


if __name__ == "__main__":
    main()
