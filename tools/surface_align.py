"""Within-person skin change between MRI sessions by SURFACE registration (Case A: the Case A participant's 2018/2022/2024 T1 from
three scanners with different contrast, field of view and slice thickness, where the volume MI registration of
ageing_delta.py fails: 2018 converged to a 14 mm scalp residual, 2024 raised in the MI metric).

Usage: python tools/surface_align.py OUT_JSON REF_SCAN SESSION_CSV
REF_SCAN: render_grid.py output of the reference session (mesh.npz with the head frame o, H).
SESSION_CSV: label, t1, epoch, model, mesh_config (same columns as ageing_delta --list).
Per session: mesh with its own config; rigid trimmed ICP of the session's skin onto the reference SCALP (head frame
y > SCALP_Y_MM, i.e. above the brows: the skull does not change); several pitch/yaw starts, the lowest trimmed
residual wins. Then, per reference face vertex, signed distance to the session's skin along the reference normal
(+ = session skin further out), only where the session's skin is within MAX_GAP_MM (no extrapolation past its
field of view). Reported: regional medians and coverage, and the scalp residual (the floor of the method).
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import mrirender as mr  # noqa: E402
from ageing_delta import region_masks, to_head  # noqa: E402

SCALP_Y_MM = 45.0     # head frame: origin between eye centre and mouth centre, y up; brows sit near y ~ 35-40 mm
TRIM = 0.8
ICP_IT = 60
MAX_GAP_MM = 8.0
STARTS_DEG = [(p, y) for p in (-20, -10, 0, 10, 20) for y in (-10, 0, 10)]


def rot(pitch, yaw):
    a, b = np.radians(pitch), np.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return Rz @ Rx


def rigid_icp(P, tree, Q, R0, t0, it=ICP_IT):
    """Trimmed point-to-point rigid ICP of P onto the points Q (KD tree). Returns R, t, trimmed mean residual."""
    R, t = R0, t0
    for _ in range(it):
        X = P @ R.T + t
        d, j = tree.query(X, workers=-1)
        k = d <= np.quantile(d, TRIM)
        a, b = X[k], Q[j[k]]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        dR = U @ D @ Vt
        R, t = dR @ R, dR @ (t - ma) + mb
    d, _ = tree.query(P @ R.T + t, workers=-1)
    return R, t, float(np.sort(d)[: int(TRIM * len(d))].mean())


TOP_MM = 120.0


def top_part(v):
    return v[v[:, 2] > v[:, 2].max() - TOP_MM]


def align(v_mov, v_ref, scalp_of):
    """Rigid transform of a session's vertices onto the reference in two stages.
    1. Pose: the top TOP_MM of both heads (same rule on both sides, so the starting centroids correspond), from a
       pitch/yaw grid of starts on ~4000 points; the best start is refined on ~20000.
    2. Scalp: only moving points that land on the reference scalp (scalp_of(points) is True: head frame above the
       brows) are fitted to the reference scalp, so the face whose change is measured does not drive the fit."""
    P, Q = top_part(v_mov), top_part(v_ref)
    tree = cKDTree(Q)
    c_mov, c_ref = P.mean(0), Q.mean(0)
    coarse = P[:: max(1, len(P) // 4000)]
    best = None
    for p, y in STARTS_DEG:
        R0 = rot(p, y)
        R, t, res = rigid_icp(coarse, tree, Q, R0, c_ref - R0 @ c_mov, it=25)
        if best is None or res < best[2]:
            best = (R, t, res, (p, y))
    R, t, _ = rigid_icp(P[:: max(1, len(P) // 20000)], tree, Q, best[0], best[1])
    S = v_ref[scalp_of(v_ref)]
    Pm = v_mov[scalp_of(v_mov @ R.T + t)]
    R, t, res = rigid_icp(Pm[:: max(1, len(Pm) // 20000)], cKDTree(S), S, R, t)
    return R, t, res, best[3]


def signed_to_surface(p, n, tree_v, v_s):
    """Signed distance from reference points p (normals n) to the session's skin: nearest session vertex, projected
    on the reference normal. NaN where the nearest session vertex is further than MAX_GAP_MM."""
    d, j = tree_v.query(p, workers=-1)
    s = np.einsum("ij,ij->i", n, v_s[j] - p)
    s[d > MAX_GAP_MM] = np.nan
    return s


def main():
    out, ref_dir, csv_path = sys.argv[1:4]
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    o, H = ref["o"], ref["H"]
    vr, fr = ref["v_world"].astype(np.float64), ref["faces"]
    nr = mr.vertex_normals(vr, fr)
    hr = to_head(vr, o, H)
    regs = region_masks(hr)
    scalp = hr[:, 1] > SCALP_Y_MM
    face = np.zeros(len(vr), bool)
    for m in regs.values():
        face |= m
    res = {"reference": os.path.basename(os.path.normpath(ref_dir)), "scalp_y_mm": SCALP_Y_MM,
           "max_gap_mm": MAX_GAP_MM, "sessions": []}
    for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
        rec = {k: r[k] for k in ("label", "epoch", "model", "mesh_config")}
        try:
            print(json.dumps({"label": r["label"], "step": "mesh"}), flush=True)
            v, f = mr.head_mesh(r["t1"], r["mesh_config"])
            print(json.dumps({"label": r["label"], "step": "align", "n_vertices": len(v)}), flush=True)
            R, t, fit_res, start = align(v, vr, lambda x: to_head(x, o, H)[:, 1] > SCALP_Y_MM)
            vs = v @ R.T + t
            tree = cKDTree(vs)
            ds = signed_to_surface(vr, nr, tree, vs)
            sc = ds[scalp]
            rec.update({"status": "ok", "icp_trimmed_residual_mm": fit_res, "best_start_deg": list(start),
                        "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
                        "scalp_abs_median_mm": float(np.nanmedian(np.abs(sc))),
                        "scalp_median_signed_mm": float(np.nanmedian(sc)),
                        "regions_median_mm": {g: (float(np.nanmedian(ds[m])) if np.isfinite(ds[m]).mean() > 0.5
                                                  else None) for g, m in regs.items()},
                        "regions_covered_frac": {g: float(np.isfinite(ds[m]).mean()) for g, m in regs.items()}})
        except Exception as e:  # a session that fails is recorded with its reason, never dropped
            rec.update({"status": f"error:{type(e).__name__}", "detail": str(e)[:200]})
        res["sessions"].append(rec)
        print(json.dumps({k: rec.get(k) for k in ("label", "status", "scalp_abs_median_mm", "regions_median_mm")}),
              flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
