"""Direct avatar-vs-avatar distance between SIMON run-1 and run-2 predictions (same topology, vertex correspondence).

Predicted vertices V / V_mean are in IMAGE PIXELS (x, y and depth in px, see gpu/run_*.py). They are converted to mm
with the render scale of each scan, mm_per_px = eye_mouth_mm / target_px from that scan's meta.json (the frontal
render is a dolly-zoom with the eye-to-mouth distance fixed at target_px). Run-2 is mapped onto run-1 by a
similarity Procrustes (as Level C allows scale); the distance is per vertex, in run-1 mm.
FLAME-topology methods (5023 vertices) are summarised over the FLAME 'face' mask and FLAME regions; LAM (dense
mesh) and 3DDFA-V2 (BFM face mesh, 38365 vertices) over all their vertices. UIKA has no vertex correspondence.
For UIKA (and, as references with a known vertex distance, DECA and LAM) a correspondence-free readout is written to
"cloud_methods": run-2 is aligned to run-1 by a trimmed similarity ICP and the distance is the symmetric median
nearest-neighbour distance in mm. A nearest-neighbour distance ignores sliding along the surface, so it is smaller
than a vertex-to-vertex distance on the same data; compare UIKA with the DECA and LAM cloud numbers, not with "methods".
Fixed 2026-11-14: the first version reported pixel distances as mm (about 1.9x too large).
Usage: python -I simrt_direct.py <preds root> <eval root with <scan>/meta.json> <FLAME_masks.pkl> <out json>
  preds root: <scan>/pred_<method>/<view>.npz and optionally <scan>/tddfa/<view>.npz
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

VIEW = "grid_y+000_p+00_f050.npz"
FLAME_METHODS = ["deca", "mica", "smirk", "gagavatar"]
OTHER = {"lam": "pred_lam", "tddfa": "tddfa"}
CLOUD = {"uika": ("pred_uika", "V_op05"), "lam": ("pred_lam", "V"), "deca": ("pred_deca", "V")}  # method: (dir, key)
CLOUD_MAX_POINTS, CLOUD_ICP_ITER, CLOUD_TRIM = 20000, 200, 0.8
FLAME_REGIONS = ["face", "forehead", "nose", "lips", "eye_region", "left_eye_region", "right_eye_region"]


def procrustes(src, dst):
    """Similarity transform (scale, R, t) mapping src onto dst, least squares (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    D = np.diag([1, 1, d])
    R = u @ D @ vt
    scale = (s * np.diag(D)).sum() / (a ** 2).sum()
    return scale * (src - ms) @ R.T + md


def cloud_distance(src, dst, seed=0):
    """Symmetric median nearest-neighbour distance between two point clouds without correspondence, after a trimmed
    similarity ICP of src onto dst (start: the clouds as given, they share the image frame). Each cloud is subsampled
    to CLOUD_MAX_POINTS with a fixed seed; each ICP step fits on the CLOUD_TRIM closest fraction of the pairs."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    sub = lambda a: a if len(a) <= CLOUD_MAX_POINTS else a[rng.choice(len(a), CLOUD_MAX_POINTS, replace=False)]  # noqa: E731
    src, dst = sub(np.asarray(src, float)), sub(np.asarray(dst, float))
    tree = cKDTree(dst)
    cur = src
    for _ in range(CLOUD_ICP_ITER):
        d, i = tree.query(cur)
        keep = d <= np.quantile(d, CLOUD_TRIM)
        ms, md = cur[keep].mean(0), dst[i[keep]].mean(0)
        a, b = cur[keep] - ms, dst[i[keep]] - md
        u, sv, vt = np.linalg.svd(b.T @ a)
        D = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        R = u @ D @ vt
        new = (sv * np.diag(D)).sum() / (a ** 2).sum() * (cur - ms) @ R.T + md
        if np.abs(new - cur).max() < 1e-6:
            cur = new
            break
        cur = new
    d12 = tree.query(cur)[0]
    d21 = cKDTree(cur).query(dst)[0]
    return float(np.median(np.concatenate([d12, d21])))


def mm_per_px(meta_path):
    m = json.loads(Path(meta_path).read_text())
    if "eye_mouth_mm" not in m or "target_px" not in m:
        raise ValueError(f"{meta_path}: no eye_mouth_mm/target_px, cannot convert px to mm")
    return float(m["eye_mouth_mm"]) / float(m["target_px"])


def main(root, eval_root, masks_pkl, out):
    root, eval_root = Path(root), Path(eval_root)
    # FLAME_masks.pkl is the official FLAME 2020 asset from the registered dataset (trusted local file, not user input)
    with open(masks_pkl, "rb") as f:
        masks = pickle.load(f, encoding="latin1")
    pairs = sorted({p.name[:-3] for p in root.glob("simrt_*_r1")} & {p.name[:-3] for p in root.glob("simrt_*_r2")})
    res = {"pairs": pairs, "view": VIEW[:-4], "align": "similarity Procrustes run-2 onto run-1",
           "unit": "mm (px * eye_mouth_mm / target_px of run-1), median per-vertex distance", "methods": {}}
    dirs = {m: f"pred_{m}" for m in FLAME_METHODS} | OTHER
    for m, sub in dirs.items():
        for key in ("V", "V_mean"):
            per = {}
            for p in pairs:
                f1, f2 = root / f"{p}_r1" / sub / VIEW, root / f"{p}_r2" / sub / VIEW
                if not (f1.exists() and f2.exists()):
                    continue
                z1, z2 = np.load(f1), np.load(f2)
                if key not in z1.files or key not in z2.files or str(z1["status"]) != "ok" or str(z2["status"]) != "ok":
                    continue
                v1, v2 = z1[key].astype(float), z2[key].astype(float)
                if v1.shape != v2.shape:
                    continue
                k = mm_per_px(eval_root / f"{p}_r1" / "meta.json")
                dist = np.linalg.norm(procrustes(v2 * k, v1 * k) - v1 * k, axis=1)
                if v1.shape[0] == 5023:
                    per[p] = {r: float(np.median(dist[masks[r]])) for r in FLAME_REGIONS if r in masks}
                else:
                    per[p] = {"all_vertices": float(np.median(dist))}
                per[p]["mm_per_px"] = k
            if per:
                keys = sorted({k for d in per.values() for k in d} - {"mm_per_px"})
                res["methods"][m + ("" if key == "V" else "_mean")] = {
                    "n_pairs": len(per),
                    "median_over_pairs": {k: float(np.median([d[k] for d in per.values()])) for k in keys},
                    "per_pair": per}
    res["cloud_methods"] = {"align": "trimmed similarity ICP run-2 onto run-1, no correspondence",
                            "unit": "mm, symmetric median nearest-neighbour distance", "methods": {}}
    for m, (sub, key) in CLOUD.items():
        per = {}
        for p in pairs:
            f1, f2 = root / f"{p}_r1" / sub / VIEW, root / f"{p}_r2" / sub / VIEW
            if not (f1.exists() and f2.exists()):
                continue
            z1, z2 = np.load(f1), np.load(f2)
            if key not in z1.files or key not in z2.files or str(z1["status"]) != "ok" or str(z2["status"]) != "ok":
                continue
            k = mm_per_px(eval_root / f"{p}_r1" / "meta.json")
            per[p] = cloud_distance(z2[key] * k, z1[key] * k)
        if per:
            res["cloud_methods"]["methods"][m] = {"key": key, "n_pairs": len(per),
                                                  "median_over_pairs": float(np.median(list(per.values()))),
                                                  "per_pair": per}
    Path(out).write_text(json.dumps(res, indent=1))
    for m, r in res["methods"].items():
        print(f"{m:16s} n={r['n_pairs']} " + " ".join(f"{k}={v:.3f}" for k, v in r["median_over_pairs"].items()))
    for m, r in res["cloud_methods"]["methods"].items():
        print(f"cloud {m:10s} n={r['n_pairs']} median_nn={r['median_over_pairs']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
