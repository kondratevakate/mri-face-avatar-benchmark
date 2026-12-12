"""Metric error of a single-image face reconstruction against the MRI head surface it was rendered from.

Levels (docs: HANDOFF experiment E2/E3)
- B  known camera: predicted image-space vertices are lifted with the TRUE camera (mm per px = Z0 / f at the face
     origin depth Z0) and rotated into the world with the true pose. One free parameter: the depth offset, which a
     weak-perspective method cannot know. Keeps the method's own size, shape and pose errors.
- C  oracle similarity: trimmed similarity ICP (rotation, translation, scale) from B. Upper bound, pure shape.
     Reports the scale it needed (size error) and a depth-only scale along the viewing axis (flattening).
Per vertex: signed point-to-plane distance to the nearest MRI vertex (+ = outside the skin) and whether that MRI
vertex was seen by the camera. Usage: python evaluate.py SCAN_DIR [SCAN_DIR ...]
"""
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import mrirender as mr  # noqa: E402

TRIM = 0.9
ICP_IT = 40
SCALE_BOUNDS = (0.75, 1.33)  # level C may change size by at most ~25-33 %; beyond that ICP is sliding, not fitting
SUB = 4  # vertex stride for the fits (BFM dense: 38,365 vertices, ~1 mm apart)


class Target:
    def __init__(self, v, faces):
        self.v = v
        self.n = mr.vertex_normals(v, faces)
        self.tree = cKDTree(v)

    def signed(self, p):
        d, j = self.tree.query(p, workers=-1)
        return np.einsum("ij,ij->i", self.n[j], p - self.v[j]), j


def lift_known_camera(V, R, t, f, size, o):
    """Image-space vertices (px, y down, z toward viewer) -> world, with depth offset 0 at the face origin."""
    c = size / 2.0
    Z0 = (R @ o + t)[2]
    s = Z0 / f
    zc = Z0 - (V[:, 2] - np.median(V[:, 2])) * s
    pc = np.c_[(V[:, 0] - c) * s, (V[:, 1] - c) * s, zc]
    return (pc - t) @ R


def fit_depth_offset(P, axis, tgt):
    """1-D search of a shift along the camera axis minimising the trimmed mean |distance| (on every SUB-th
    vertex; the returned cloud is complete)."""
    Ps = P[::SUB]

    def cost(dz):
        d = np.abs(tgt.signed(Ps + dz * axis)[0])
        return np.sort(d)[: int(TRIM * len(d))].mean()
    grid = np.arange(-120, 121, 4.0)
    best = grid[np.argmin([cost(g) for g in grid])]
    fine = np.arange(best - 4, best + 4.01, 0.25)
    best = fine[np.argmin([cost(g) for g in fine])]
    return P + best * axis, float(best)


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, Rm, md - s * Rm @ ms


def similarity_icp(P, tgt, bounds=SCALE_BOUNDS):
    """Trimmed similarity ICP fitted on every SUB-th vertex, applied to the whole cloud. The cumulative scale is
    kept inside `bounds`: an unbounded similarity can inflate a poor prediction until it wraps the whole head
    (seen as +97..+165 % on CelebA-prepped views). Returns (Q, total scale, whether the bound was hit)."""
    s_tot, Q, hit = 1.0, P.copy(), False
    for _ in range(ICP_IT):
        Qs = Q[::SUB]
        _, j = tgt.tree.query(Qs, workers=-1)
        q = tgt.v[j]
        r = np.linalg.norm(Qs - q, axis=1)
        k = r <= np.quantile(r, TRIM)
        s, Rm, _ = umeyama(Qs[k], q[k])
        s_new = float(np.clip(s_tot * s, *bounds))
        if s_new != s_tot * s:
            hit = True
        s = s_new / s_tot
        tr = q[k].mean(0) - s * Rm @ Qs[k].mean(0)
        Q = s * Q @ Rm.T + tr
        s_tot = s_new
    return Q, s_tot, hit


def depth_scale(Q, axis, tgt, it=5):
    """Depth ratio of the prediction along the viewing axis: 1 / (the axial stretch about the centroid that best
    fits point-to-plane). < 1: the predicted face is too flat; > 1: too deep."""
    c = Q.mean(0)
    s = 1.0
    for _ in range(it):
        Qs = c + (Q - c) + (s - 1) * np.outer((Q - c) @ axis, axis)
        d, j = tgt.signed(Qs)
        g = (tgt.n[j] @ axis) * ((Q - c) @ axis)
        k = np.abs(d) <= np.quantile(np.abs(d), TRIM)
        s -= float((g[k] * d[k]).sum() / max((g[k] ** 2).sum(), 1e-9))
    return 1.0 / s


def summarize(d, seen):
    a = np.abs(d)
    out = {"median_abs": float(np.median(a)), "p90_abs": float(np.quantile(a, 0.9)),
           "median_signed": float(np.median(d))}
    for tag, m in (("seen", seen), ("unseen", ~seen)):
        out[f"median_abs_{tag}"] = float(np.median(a[m])) if m.sum() > 50 else None
    out["frac_seen"] = float(seen.mean())
    return out


PREDICTORS = {  # variant -> (prediction dir, [(model name, array key)])
    "raw": ("tddfa", [("tddfa", "V"), ("meanface", "V_mean")]),
    "v2": ("tddfa_v2", [("tddfa", "V"), ("meanface", "V_mean")]),
    "sim": ("tddfa_sim", [("tddfa", "V"), ("meanface", "V_mean")]),
    "mb05": ("tddfa_mb05", [("tddfa", "V"), ("meanface", "V_mean")]),
    "mediapipe": ("mediapipe", [("mediapipe", "V")]),
}


def resolve_variant(variant):
    """Built-in variants above, or "ext:<method>" for any method that follows pred_contract.py
    (<scan>/pred_<method>/<view>.npz)."""
    if variant.startswith("ext:"):
        m = variant[4:]
        return f"pred_{m}", [(m, "V")]
    return PREDICTORS[variant]


def photo_to_render(V, A):
    """Real photo views: the method ran on the photo, so its image-space vertices are in photo px. A (2 x 3) is the
    2D similarity photo -> frontal MRI render (from photo_views.py); x, y map through A and depth scales by the same
    factor. After this the vertices are evaluated like a prediction on the frontal render (level C only)."""
    s = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
    return np.c_[V[:, :2] @ A[:, :2].T + A[:, 2], V[:, 2] * s]


def lift_metric_camera(Vc, R, t):
    """Level A: the method's own metric mesh in OpenCV camera mm -> world with the TRUE camera, no fitting."""
    return (Vc - t) @ R


COMPLETE_MM = 2.0  # an MRI face vertex counts as covered when a predicted point lies within this distance


def face_mask(v_world, o, H):
    """Common evaluation mask, defined on the MRI (never on a method's own topology): the seven head-frame regions
    used by the ageing analysis. Returns (face bool per MRI vertex, {region: bool per MRI vertex})."""
    from ageing_delta import region_masks, to_head
    regs = region_masks(to_head(v_world, o, H))
    face = np.zeros(len(v_world), bool)
    for m in regs.values():
        face |= m
    return face, regs


def face_metrics(d, j, P, seen_gt, face, regs, v_gt):
    """Masked accuracy and completeness, so methods with different output extents compare on the same skin.
    accuracy: predicted points whose nearest MRI vertex j lies in the mask (signed d as in summarize);
    completeness: masked MRI vertices -> nearest predicted point (unsigned mm), overall and over seen vertices.
    A method that returns only part of the face scores well on accuracy and badly on completeness."""
    keep = face[j]
    out = {"n_pred_in_mask": int(keep.sum())}
    if keep.sum() > 50:
        out.update(summarize(d[keep], seen_gt[j[keep]]))
        out["regions_median_abs"] = {k: (float(np.median(np.abs(d[keep & m[j]]))) if (keep & m[j]).sum() > 20 else None)
                                     for k, m in regs.items()}
        # signed (+ = prediction outside the skin): needed for longitudinal change, where |d| hides the direction
        out["regions_median_signed"] = {k: (float(np.median(d[keep & m[j]])) if (keep & m[j]).sum() > 20 else None)
                                        for k, m in regs.items()}
    c, _ = cKDTree(P).query(v_gt[face], workers=-1)
    s = seen_gt[face]
    out["completeness_median_mm"] = float(np.median(c))
    out["completeness_frac_within"] = float((c <= COMPLETE_MM).mean())
    out["completeness_frac_within_seen"] = float((c[s] <= COMPLETE_MM).mean()) if s.sum() > 50 else None
    return out


def evaluate_scan(scan, variant="raw"):
    pdir, models = resolve_variant(variant)
    suf = "" if variant == "raw" else "_" + variant.replace(":", "-")
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    meta = json.load(open(os.path.join(scan, "meta.json")))
    tgt = Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    o, H = mesh["o"], mesh["H"]
    face, regs = face_mask(tgt.v, o, H)
    rows, maps = [], {}
    only = os.environ.get("EVAL_VIEWS")  # regex on view names (budget: H8 protocol reads the frontal view only)
    for vm in meta["views"]:
        name = vm["name"]
        if only and not re.search(only, name):  # recorded as a status, so a reader can tell filtered from failed
            rows.append({"view": name, **{k: vm[k] for k in ("kind", "yaw", "pitch", "f_equiv_mm")},
                         "status": "not_run_filtered"})
            continue
        pth = os.path.join(scan, pdir, name + ".npz")
        if not os.path.exists(pth):  # view not run (priority subset, budget stop): a status, never a silent skip
            rows.append({"view": name, **{k: vm[k] for k in ("kind", "yaw", "pitch", "f_equiv_mm")}, "status": "not_run"})
            continue
        pred = np.load(pth)
        if str(pred["status"]) != "ok":
            rows.append({"view": name, **{k: vm[k] for k in ("kind", "yaw", "pitch", "f_equiv_mm")}, "status": str(pred["status"])})
            continue
        cam = np.load(os.path.join(scan, "views", name + ".npz"))
        R, t, f, size = cam["R"], cam["t"], float(cam["f"]), int(cam["size"])
        vis = np.unpackbits(cam["visible"])[: len(tgt.v)].astype(bool)
        axis = R[2]  # camera viewing direction in the world
        row = {"view": name, **{k: vm[k] for k in ("kind", "yaw", "pitch", "f_equiv_mm")}, "status": "ok"}
        photo_A = cam["img_A"].astype(np.float64) if "img_A" in cam.files else None
        if photo_A is not None:  # the true camera of a photo is unknown: levels A and B do not apply, C does
            row["photo"] = True
        if "V_cam_mm" in pred.files and photo_A is None:  # level A, metric methods on renders only
            PA = lift_metric_camera(pred["V_cam_mm"].astype(np.float64), R, t)
            dA, jA = tgt.signed(PA)
            row[f"{models[0][0]}_A"] = {**summarize(dA, vis[jA]), "face": face_metrics(dA, jA, PA, vis, face, regs, tgt.v)}
            maps[f"{models[0][0]}_A/{name}"] = dA.astype(np.float16)
        for model, key in models:
            V = pred[key].astype(np.float64)
            if photo_A is not None:
                V = photo_to_render(V, photo_A)
            P0 = lift_known_camera(V, R, t, f, size, o)
            PB, dz = fit_depth_offset(P0, axis, tgt)
            dB, jB = tgt.signed(PB)
            PC, sC, hit = similarity_icp(PB, tgt)
            dC, jC = tgt.signed(PC)
            row[f"{model}_B"] = {**summarize(dB, vis[jB]), "depth_offset_mm": dz,
                                 "face": face_metrics(dB, jB, PB, vis, face, regs, tgt.v)}
            row[f"{model}_C"] = {**summarize(dC, vis[jC]), "icp_scale": sC, "icp_scale_bounded": hit, "size_error": 1.0 / sC - 1.0,
                                 "depth_scale": depth_scale(PC, axis, tgt),
                                 "face": face_metrics(dC, jC, PC, vis, face, regs, tgt.v)}
            maps[f"{model}_B/{name}"] = dB.astype(np.float16)
            maps[f"{model}_C/{name}"] = dC.astype(np.float16)
            maps[f"{model}_seenB/{name}"] = vis[jB]
        rows.append(row)
        print(json.dumps({"view": name, **{f"{m}_B": round(row[f"{m}_B"]["median_abs"], 2) for m, _ in models}}),
              flush=True)
    np.savez_compressed(os.path.join(scan, f"eval_maps{suf}.npz"), **{k.replace("/", "__"): v for k, v in maps.items()})
    json.dump(rows, open(os.path.join(scan, f"eval{suf}.json"), "w"), indent=1)
    return rows


def main():
    """python evaluate.py [--variant raw|v2|sim|mb05|mediapipe|ext:<method>] SCAN_DIR [...]"""
    args, variant = sys.argv[1:], "raw"
    if args and args[0] == "--variant":
        variant, args = args[1], args[2:]
    for scan in args:
        rows = evaluate_scan(scan, variant)
        ok = [r for r in rows if r["status"] == "ok"]
        print(json.dumps({"scan": os.path.basename(scan), "views_ok": len(ok), "views": len(rows)}))


if __name__ == "__main__":
    main()
