"""Post hoc sensitivity check (2026-11-16): best-fit alignment fitted on the face only, for whole-head outputs.

evaluate.py fits the similarity of level C on every predicted point. For Gaussian avatars the prediction is the whole
head, so the fit can trade facial error for the back of the head. Here the prediction is first placed with the true
camera (level B), cropped to the points whose nearest MRI vertex lies in the common facial mask, and the same
trimmed similarity ICP is fitted on that crop only ("C_face"). Levels B and C are recomputed as in evaluate.py so
that the output can be compared with the saved evaluation.

Keys per prediction file: V (all Gaussian centers), V_op05 (opacity >= 0.5), V_mean (default face).
This check was added after the main results were seen; it is a sensitivity analysis, not part of the fixed protocol.

Usage: python facefit_check.py ROOT OUT_JSON VIEW METHOD [METHOD ...]
  ROOT/<scan>/{mesh.npz, views/<VIEW>.npz, pred_<METHOD>/<VIEW>.npz}
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402
from paper_analysis import N_BOOT  # noqa: E402

KEYS = ("V", "V_op05", "V_mean")
SEED = 20261116
MIN_POINTS = 50  # as in evaluate.face_metrics: fewer points in the mask are counted, not scored


def crop_to_face(P, tgt, face):
    """Predicted points whose nearest MRI vertex lies in the facial mask."""
    _, j = tgt.signed(P)
    return P[face[j]]


def score(P, tgt, vis, face, regs):
    d, j = tgt.signed(P)
    m = ev.face_metrics(d, j, P, vis, face, regs, tgt.v)
    return {"median_abs": m.get("median_abs"), "coverage": m["completeness_frac_within"],
            "n_pred_in_mask": m["n_pred_in_mask"]}


def evaluate_pred(V, tgt, cam, o, face, regs):
    R, t, f, size = cam["R"], cam["t"], float(cam["f"]), int(cam["size"])
    vis = np.unpackbits(cam["visible"])[: len(tgt.v)].astype(bool)
    PB, _ = ev.fit_depth_offset(ev.lift_known_camera(V.astype(np.float64), R, t, f, size, o), R[2], tgt)
    PC, sC, _ = ev.similarity_icp(PB, tgt)
    out = {"B": score(PB, tgt, vis, face, regs), "C": {**score(PC, tgt, vis, face, regs), "icp_scale": sC}}
    crop = crop_to_face(PB, tgt, face)
    if len(crop) > MIN_POINTS * ev.SUB:
        PF, sF, _ = ev.similarity_icp(crop, tgt)
        out["C_face"] = {**score(PF, tgt, vis, face, regs), "icp_scale": sF, "n_fit": int(len(crop))}
    return out


def run(root, view, methods):
    rows = {}
    for scan in sorted(os.listdir(root)):
        sd = os.path.join(root, scan)
        if not os.path.exists(os.path.join(sd, "mesh.npz")):
            continue
        mesh = np.load(os.path.join(sd, "mesh.npz"))
        tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
        face, regs = ev.face_mask(tgt.v, mesh["o"], mesh["H"])
        cam = np.load(os.path.join(sd, "views", view + ".npz"))
        for m in methods:
            p = os.path.join(sd, f"pred_{m}", view + ".npz")
            if not os.path.exists(p):
                rows[f"{scan}/{m}"] = {"status": "no_prediction"}
                continue
            pred = np.load(p)
            if str(pred["status"]) != "ok":
                rows[f"{scan}/{m}"] = {"status": str(pred["status"])}
                continue
            rows[f"{scan}/{m}"] = {"status": "ok", **{k: evaluate_pred(pred[k], tgt, cam, mesh["o"], face, regs)
                                                      for k in KEYS if k in pred.files}}
        print(scan, flush=True)
    return rows


def boot(v, rng):
    v = np.asarray(v, float)
    b = [np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)]
    return {"n_scans": int(len(v)), "median": float(np.median(v)),
            "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}


def summarize(rows, methods, rng):
    res = {}
    for m in methods:
        ok = {k.split("/")[0]: r for k, r in rows.items() if k.endswith("/" + m) and r["status"] == "ok"}
        res[m] = {"n_ok": len(ok), "n_failed": sum(k.endswith("/" + m) and r["status"] != "ok" for k, r in rows.items())}
        for key in KEYS:
            for lv in ("B", "C", "C_face"):
                v = [r[key][lv]["median_abs"] for r in ok.values()
                     if key in r and lv in r[key] and r[key][lv]["median_abs"] is not None]
                if v:
                    e = boot(v, rng)
                    e["coverage"] = float(np.median([r[key][lv]["coverage"] for r in ok.values()
                                                     if key in r and lv in r[key]]))
                    res[m].setdefault(key, {})[lv] = e
        for key in ("V", "V_op05"):  # paired difference to the default face at the same level
            for lv in ("B", "C", "C_face"):
                d = [r[key][lv]["median_abs"] - r["V_mean"][lv]["median_abs"] for r in ok.values()
                     if key in r and "V_mean" in r and lv in r[key] and lv in r["V_mean"]
                     and r[key][lv]["median_abs"] is not None and r["V_mean"][lv]["median_abs"] is not None]
                if d:
                    res[m].setdefault(key + "_minus_V_mean", {})[lv] = boot(d, rng)
    return res


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    root, out, view, methods = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    rows = run(root, view, methods)
    res = {"root": os.path.basename(os.path.normpath(root)), "view": view, "n_boot": N_BOOT, "seed": SEED,
           "note": "post hoc sensitivity check; C_face fits the similarity on predicted points whose nearest MRI "
                   "vertex lies in the facial mask after true-camera placement",
           "summary": summarize(rows, methods, np.random.default_rng(SEED)), "per_scan": rows}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
