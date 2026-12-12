"""S2 smoke metrics for FLAME-topology methods on the celebrity photo arm (protocol P0, A1).

For each method folder with per-photo V and V_mean (5023 x 3, bundle pixels): V is similarity-aligned onto its
own V_mean over the FLAME face mask; the residual is carried into the FLAME mean-shape frame (mm) by the
similarity that maps V_mean onto the mean shape. Reports the to-template distance a and the pair distance b in
mm and in units of the outer inter-ocular distance (IOD) of the FLAME mean, next to the S1 values of 3DDFA-V2.

Usage (system Python): python src/celeb_s2_flame.py --p0 S2_DIR S1_METRICS_JSON
Writes S2_DIR/s2_qc_PRIVATE.png (photo with V and V_mean per method; the PI only), s2_residual_maps.png
(face-free) and s2_metrics.json (aggregates).
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flame_assets  # noqa: E402
from celeb_s1_metrics import umeyama, apply  # noqa: E402
from celeb_s1b_time import vertex_normals, diverging  # noqa: E402

METHODS = ("deca", "gagavatar")


def residuals(V, Vm, F):
    from celeb_frames import mesh_residual
    out = np.zeros_like(V)
    out[F["face"]] = mesh_residual(V, Vm, F["v"], F["face"])  # mm, FLAME mean frame (model-handed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("s2")
    ap.add_argument("s1_metrics")
    a = ap.parse_args()
    import cv2
    F = flame_assets.load()
    face, n = F["face"], vertex_normals(F["v"], F["f"])
    if n[face][:, 2].mean() < 0:
        n = -n
    res = {"preprocessing": "P0", "status": "S2 smoke, 1 identity", "flame_iod_mm": round(F["iod_mm"], 2),
           "n_face_vertices": int(len(face)), "methods": {}}
    s1 = json.load(open(a.s1_metrics))
    res["tddfa_s1_same_photos"] = {"a_mm": s1["tddfa"]["a_to_template_mm"]["median"],
                                   "b_mm": s1["tddfa"]["b_pair_mm"]["median"],
                                   "a_iod": s1["tddfa"]["a_to_template_iod"]["median"],
                                   "b_iod": s1["tddfa"]["b_pair_iod"]["median"]}
    views = os.path.join(a.s2, "bundle", "I01", "views")
    names, sheet_rows, maps = None, {}, []
    for m in METHODS:
        fs = sorted(glob.glob(os.path.join(a.s2, "gpu-out", m, "*.npz")))
        names = names or [os.path.splitext(os.path.basename(f))[0] for f in fs]
        R, secs, bad = [], [], 0
        for f in fs:
            z = np.load(f)
            if str(z["status"]) != "ok":
                bad += 1
                continue
            V, Vm = z["V"].astype(np.float64), z["V_mean"].astype(np.float64)
            R.append(residuals(V, Vm, F)[face])
            secs.append(float(z["runtime_s"]))
            stem = os.path.splitext(os.path.basename(f))[0]
            img = None
            for ext in (".png", ".jpg"):
                c = glob.glob(os.path.join(views, "**", stem + ext), recursive=True)
                if c:
                    img = cv2.imread(c[0])
            if img is not None:
                t = []
                for pts, col in ((V, (0, 160, 0)), (Vm, (0, 0, 220))):
                    o = img.copy()
                    for x, y in pts[face][::3, :2]:
                        if 0 <= x < o.shape[1] and 0 <= y < o.shape[0]:
                            cv2.circle(o, (int(x), int(y)), 1, col, -1)
                    t.append(cv2.resize(o, (220, 220)))
                sheet_rows.setdefault(stem, []).extend(t)
        R = np.array(R)
        a_mm = np.linalg.norm(R, axis=2).mean(1)
        b_mm = np.array([np.linalg.norm(R[i] - R[j], axis=1).mean()
                         for i, j in itertools.combinations(range(len(R)), 2)])

        def q(x):
            return {"median": round(float(np.median(x)), 3), "min": round(float(np.min(x)), 3),
                    "max": round(float(np.max(x)), 3)}
        res["methods"][m] = {"n_ok": int(len(R)), "n_failed": bad, "s_per_photo_median": round(float(np.median(secs)), 2),
                             "a_to_template_mm": q(a_mm), "b_pair_mm": q(b_mm),
                             "a_to_template_iod": q(a_mm / F["iod_mm"]), "b_pair_iod": q(b_mm / F["iod_mm"]),
                             "b_over_a": round(float(np.median(b_mm) / np.median(a_mm)), 2)}
        # face-free maps: signed residual along the mean-shape normal, per photo, on the FLAME mean face
        d = np.einsum("pvk,vk->pv", R, n[face])
        xy = F["v"][face][:, :2]
        xy = (xy - xy.min(0)) / np.ptp(xy, axis=0).max() * 150 + 5
        row = []
        for k in range(len(d)):
            c = np.full((160, 160, 3), 255, np.uint8)
            col = diverging(d[k], 2.0)
            for v in np.argsort(F["v"][face][:, 2]):
                cv2.circle(c, (int(xy[v, 0]), int(160 - xy[v, 1])), 2, tuple(int(x) for x in col[v]), -1)
            row.append(c)
        lab = np.full((160, 110, 3), 255, np.uint8)
        cv2.putText(lab, m, (4, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        maps.append(np.hstack([lab] + row))
    cv2.imwrite(os.path.join(a.s2, "s2_residual_maps.png"), np.vstack(maps))
    if sheet_rows:
        cv2.imwrite(os.path.join(a.s2, "s2_qc_PRIVATE.png"),
                    np.vstack([np.hstack(sheet_rows[k]) for k in sorted(sheet_rows) if len(sheet_rows[k]) == 4]))
    res["qc_sheet_rows"] = len(sheet_rows)
    json.dump(res, open(os.path.join(a.s2, "s2_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
