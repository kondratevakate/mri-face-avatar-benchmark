"""Per-session geometric correction after the rigid cranium registration: a smooth displacement field fitted to
bone patch residuals (gradnl_patches.py output), as a gradient-nonlinearity (GNL) proxy.

Model: the reference point p corresponds to the session point T(p + g(T(p))), where T is the rigid cranium
transform of ageing_delta.register and g is a displacement field (reference LPS mm) written as a polynomial in the
SESSION world coordinates x = T(p) (where GNL lives; world (0,0,0) ~ isocentre only for scanner-native headers).
Nested models: rigid (g = 0), affine (degree 1), poly2, poly3.

Fit set: skull bone patches (never skin; brain only in the sensitivity variant, because brain atrophy with age
would be absorbed into the scale and erase ageing signal). Selection per session: 5-fold cross-validation over the
face-bone patches (each fold: fit on skull + the other face-bone folds, test on the held-out fold), the simplest
model within MIN_GAIN_MM of the best CV error wins; BIC on the fit set is reported. The final transform is refit on
skull + all face bone with the chosen model. Also reported: pure extrapolation (fit on skull only, test on all
face bone), and the skin residual after correction (facial change + skin noise; skin is never fitted).

Usage: python gradnl_fit.py --config gf_v1 RUN_DIR SCANNERS_CSV
Writes RUN_DIR/transform_<row>.npz, RUN_DIR/fit_table.csv, RUN_DIR/fit_summary.json.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
CLASSES = ("brain", "skull", "face_bone", "face_skin")
MODELS = ("rigid", "affine", "poly2", "poly3")
DEGREE = {"rigid": None, "affine": 1, "poly2": 2, "poly3": 3}

FIT_CONFIGS = {
    "gf_v1": dict(
        scale_mm=100.0,       # coordinates divided by this before the polynomial (conditioning)
        k_folds=5,
        min_gain_mm=0.05,     # a more complex model must beat the simpler one by this much (CV median)
        min_points_per_coef=3.0,  # a model needs at least this many fit points per coefficient (per component)
        seed=0,
    ),
}


def get_fit_config(name):
    if not name:
        raise ValueError("fit config name is required (e.g. gf_v1)")
    if name not in FIT_CONFIGS:
        raise KeyError(f"unknown fit config {name!r}; known: {sorted(FIT_CONFIGS)}")
    return dict(FIT_CONFIGS[name], name=name)


def monomials(degree):
    return [(i, j, k) for d in range(degree + 1) for i in range(d + 1) for j in range(d + 1 - i)
            for k in [d - i - j]]


def features(x, degree, scale_mm):
    q = np.asarray(x, float) / scale_mm
    return np.column_stack([q[:, 0] ** i * q[:, 1] ** j * q[:, 2] ** k for i, j, k in monomials(degree)])


def fit_field(x, u, model, scale_mm):
    """Least-squares coefficients (n_features, 3) of g(x) for the model; rigid -> None."""
    if DEGREE[model] is None:
        return None
    coef, *_ = np.linalg.lstsq(features(x, DEGREE[model], scale_mm), np.asarray(u, float), rcond=None)
    return coef


def eval_field(x, model, coef, scale_mm):
    if DEGREE[model] is None:
        return np.zeros((len(x), 3))
    return features(x, DEGREE[model], scale_mm) @ coef


def n_coef(model):
    return 0 if DEGREE[model] is None else len(monomials(DEGREE[model]))


def bic(x, u, model, coef, scale_mm):
    r = np.asarray(u, float) - eval_field(x, model, coef, scale_mm)
    n = r.size
    return float(n * np.log(np.mean(r ** 2) + 1e-12) + 3 * n_coef(model) * np.log(n))


def select_model(x_fit, u_fit, x_fb, u_fb, cfg):
    """CV over face-bone patches. Returns (chosen model, {model: cv median error}, {model: bic})."""
    rng = np.random.default_rng(cfg["seed"])
    folds = np.array_split(rng.permutation(len(x_fb)), cfg["k_folds"]) if len(x_fb) >= cfg["k_folds"] else []
    cv, bics = {}, {}
    for m in MODELS:
        n_fit = len(x_fit) + len(x_fb) - (len(x_fb) // max(1, cfg["k_folds"]))
        if n_coef(m) and n_fit < cfg["min_points_per_coef"] * n_coef(m):
            continue
        errs = []
        for f in folds:
            keep = np.setdiff1d(np.arange(len(x_fb)), f)
            X = np.vstack([x_fit, x_fb[keep]])
            U = np.vstack([u_fit, u_fb[keep]])
            c = fit_field(X, U, m, cfg["scale_mm"])
            errs.append(np.linalg.norm(u_fb[f] - eval_field(x_fb[f], m, c, cfg["scale_mm"]), axis=1))
        if not errs:
            continue
        cv[m] = float(np.median(np.concatenate(errs)))
        X, U = np.vstack([x_fit, x_fb]), np.vstack([u_fit, u_fb])
        bics[m] = bic(X, U, m, fit_field(X, U, m, cfg["scale_mm"]), cfg["scale_mm"])
    if not cv:
        raise ValueError("no model could be evaluated (too few face-bone patches)")
    chosen = "rigid"
    for m in MODELS:  # nested order: accept a more complex model only for a real CV gain
        if m in cv and m != "rigid" and cv[m] < cv[chosen] - cfg["min_gain_mm"]:
            chosen = m
    return chosen, cv, bics


def rigid_apply(tparams, p):
    """ageing_delta Euler3D parameters np.r_[matrix(9), translation(3), center(3)] applied to points (n, 3)."""
    M, t, c = np.asarray(tparams[:9]).reshape(3, 3), np.asarray(tparams[9:12]), np.asarray(tparams[12:15])
    return (np.asarray(p, float) - c) @ M.T + c + t


def rigid_inverse(tparams, x):
    M, t, c = np.asarray(tparams[:9]).reshape(3, 3), np.asarray(tparams[9:12]), np.asarray(tparams[12:15])
    return (np.asarray(x, float) - c - t) @ np.linalg.inv(M).T + c


def apply_ref_to_session(tr, p):
    """Reference LPS points -> session LPS points with the corrected transform T(p + g(T(p)))."""
    p = np.asarray(p, float)
    g = eval_field(rigid_apply(tr["rigid"], p), str(tr["model"]), tr["coef"], float(tr["scale_mm"]))
    return rigid_apply(tr["rigid"], p + g)


def apply_session_to_ref(tr, x, iters=20, tol_mm=1e-4):
    """Inverse by fixed-point iteration p = T^-1(x) - g(T(p)); converges because g is small and smooth."""
    q = rigid_inverse(tr["rigid"], x)
    p = q.copy()
    for _ in range(iters):
        p_new = q - eval_field(rigid_apply(tr["rigid"], p), str(tr["model"]), tr["coef"], float(tr["scale_mm"]))
        if np.max(np.abs(p_new - p)) < tol_mm:
            return p_new
        p = p_new
    raise RuntimeError("inverse did not converge")


def fit_session(z, cfg, brain_in_fit=False):
    """One session's patches npz-like dict -> (transform dict, record)."""
    ok, cls, x, u = z["ok"], z["cls"], np.asarray(z["x_ses"], float), np.asarray(z["u"], float)
    sel = {c: ok & (cls == i) for i, c in enumerate(CLASSES)}
    fit_cls = ("skull", "brain") if brain_in_fit else ("skull",)
    fm = np.any([sel[c] for c in fit_cls], axis=0)
    x_fit, u_fit = x[fm], u[fm]
    x_fb, u_fb = x[sel["face_bone"]], u[sel["face_bone"]]
    chosen, cv, bics = select_model(x_fit, u_fit, x_fb, u_fb, cfg)
    rec = {"chosen": chosen, **{f"cv_face_bone_{m}_mm": round(v, 3) for m, v in cv.items()},
           **{f"bic_{m}": round(v, 1) for m, v in bics.items()},
           "n_fit": int(fm.sum()), "n_face_bone": int(sel["face_bone"].sum())}
    for m in MODELS:  # pure extrapolation from the skull (or skull + brain) to the face bone
        if m == "rigid" or len(x_fit) >= cfg["min_points_per_coef"] * n_coef(m):
            c = fit_field(x_fit, u_fit, m, cfg["scale_mm"])
            rec[f"extrap_face_bone_{m}_mm"] = round(float(np.median(
                np.linalg.norm(u_fb - eval_field(x_fb, m, c, cfg["scale_mm"]), axis=1))), 3)
    X, U = np.vstack([x_fit, x_fb]), np.vstack([u_fit, u_fb])
    coef = fit_field(X, U, chosen, cfg["scale_mm"])
    for c in CLASSES:  # residual per tissue before / after the final transform (skin never fitted)
        m = sel[c]
        if m.any():
            rec[f"{c}_before_mm"] = round(float(np.median(np.linalg.norm(u[m], axis=1))), 3)
            rec[f"{c}_after_mm"] = round(float(np.median(np.linalg.norm(
                u[m] - eval_field(x[m], chosen, coef, cfg["scale_mm"]), axis=1))), 3)
    if chosen != "rigid":
        q = np.zeros((1, 3))
        A = np.column_stack([(eval_field(q + 0.5 * e, chosen, coef, cfg["scale_mm"])
                              - eval_field(q - 0.5 * e, chosen, coef, cfg["scale_mm"]))[0] for e in np.eye(3)])
        rec["scale_pct_at_origin"] = round(100 * float(np.trace(A)) / 3, 3)
    tr = {"rigid": np.asarray(z["transform"], float), "model": chosen,
          "coef": np.zeros((0, 3)) if coef is None else coef, "scale_mm": cfg["scale_mm"]}
    return tr, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("run")
    ap.add_argument("scanners")
    args = ap.parse_args()
    cfg = get_fit_config(args.config)
    import gradnl_qc as q
    scanners = q.scanner_lookup(args.scanners)
    summ = {r["row"]: r for r in json.load(open(os.path.join(args.run, "gradnl.json"))) if r["status"] == "ok"}
    rows_out = []
    for path in sorted(glob.glob(os.path.join(args.run, "patches_*.npz"))):
        row = int(os.path.basename(path)[8:-4])
        if row not in summ:
            continue
        z = dict(np.load(path))
        s = summ[row]
        sc = scanners.get((s["session"], s["run"]), {})
        base = {"row": row, "session": s["session"], "run": s["run"], "model_scanner": s["model"],
                "gnl_correction": sc.get("distortion_correction", "?"), "header_native": sc.get("header_native", "?"),
                "fit_config": cfg["name"], "patch_config": s["config"]}
        for variant, brain in (("bone", False), ("bone_brain", True)):
            try:
                tr, rec = fit_session(z, cfg, brain_in_fit=brain)
                if variant == "bone":
                    np.savez(os.path.join(args.run, f"transform_{row}.npz"), **tr, fit_config=cfg["name"],
                             patch_config=s["config"], convention="ref p -> session T(p + g(T(p))); LPS mm")
                rows_out.append({**base, "variant": variant, "status": "ok", **rec})
            except (ValueError, np.linalg.LinAlgError) as e:
                rows_out.append({**base, "variant": variant, "status": f"error:{e}"})
    keys = sorted({k for r in rows_out for k in r}, key=lambda k: (k not in ("row", "session", "variant"), k))
    with open(os.path.join(args.run, "fit_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows_out)
    json.dump(rows_out, open(os.path.join(args.run, "fit_summary.json"), "w"), indent=1)
    for r in rows_out:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
