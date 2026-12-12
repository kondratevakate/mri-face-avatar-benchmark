"""Skin-surface agreement of two T1 scans of one session, for any list of scan pairs.

Same algorithm and constants as t1_repeat_agreement.py (which only globs SIMON run-1/run-2 and runs at import):
trimmed rigid ICP of scan B onto scan A (removes head motion), signed point-to-plane distance from each scan-A face
vertex to the motion-corrected scan-B surface (|d| > 15 mm = missing), scan A placed in the reference head frame by
rigid ICP onto the reference mesh to label the regions of ageing_delta.REGIONS; RIGID = forehead, temples, nose;
MOBILE = periorbital, lips, chin.

Usage: python repeat_agreement_pairs.py REF_MESH_DIR PAIRS_CSV OUT_JSON [MAP_DIR]
With MAP_DIR, per pair <label>_map.npz is written there (xyz = scan-A face vertices, d = signed distance in mm with NaN
= missing, region = index into REGION_NAMES, -1 = no region; "dropped" marks vertices of dropped regions). Maps hold
face geometry: keep MAP_DIR in the private data folder, never in git.
PAIRS_CSV columns: label, t1_a, t1_b, drop_regions (space-separated region names to treat as missing, e.g. a nose cut
by the field of view; may be empty). Dropped regions are excluded from the per-region values and from the RIGID and
MOBILE pools, and are listed in the record. Prints only aggregate lines (no image content).
"""
import csv
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mrirender as mr  # noqa: E402
from ageing_delta import REGIONS, region_masks  # noqa: E402

RIGID, MOBILE = ("forehead", "temples", "nose"), ("periorbital", "lips", "chin")
MESH_CONFIG = "t1_v1"
FRONT_MM = 60.0
MAX_ABS_MM = 15.0
REF_FIT_MAX_MM = 3.0


def rigid_icp(P, tree, V, it=40):
    """Trimmed (90%) rigid ICP of points P onto the vertices V behind tree; identical to t1_repeat_agreement."""
    Q = P.copy()
    for _ in range(it):
        Qs = Q[::3]
        _, j = tree.query(Qs, workers=-1)
        q = V[j]
        r = np.linalg.norm(Qs - q, axis=1)
        k = r <= np.quantile(r, 0.9)
        a, b = Qs[k], q[k]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        Rm = U @ D @ Vt
        Q = (Q - ma) @ Rm.T + mb
    return Q


def pair_agreement(path_a, path_b, ref, drop=(), map_path=None):
    unknown = set(drop) - set(REGIONS)
    if unknown:
        raise ValueError(f"unknown regions to drop: {sorted(unknown)}")
    ref_v = ref["v_world"].astype(np.float64)
    ref_tree = cKDTree(ref_v)
    v1, f1 = mr.head_mesh(path_a, MESH_CONFIG)
    v2, _ = mr.head_mesh(path_b, MESH_CONFIG)
    n1 = mr.vertex_normals(v1, f1)
    tree = cKDTree(v1)
    y_front = v1[:, 1].max() - FRONT_MM
    P = rigid_icp(v2, tree, v1)
    out = {}
    for lab, Q in (("as_acquired", v2), ("rigid", P)):
        q = Q[Q[:, 1] > y_front]
        _, j = tree.query(q, workers=-1)
        d = np.einsum("ij,ij->i", n1[j], q - v1[j])
        out[lab] = {"median_abs": round(float(np.median(np.abs(d))), 2),
                    "p90_abs": round(float(np.quantile(np.abs(d), .9)), 2),
                    "median_signed": round(float(np.median(d)), 2)}
    v1_ref = rigid_icp(v1 - v1.mean(0) + ref_v.mean(0), ref_tree, ref_v)
    fit = float(np.median(ref_tree.query(v1_ref, workers=-1)[0]))
    out["ref_fit_median_mm"] = round(fit, 2)
    if fit > REF_FIT_MAX_MM:
        out["regions_error"] = "reference fit failed"
        return out
    regs = region_masks((v1_ref - ref["o"]) @ ref["H"].T)
    _, j2 = cKDTree(P).query(v1, workers=-1)
    dv = np.einsum("ij,ij->i", n1, P[j2] - v1)
    dv[np.abs(dv) > MAX_ABS_MM] = np.nan
    keep = {k: m for k, m in regs.items() if k not in drop}
    if map_path:
        fr = v1[:, 1] > y_front
        reg_id = np.full(len(v1), -1, np.int8)
        for i, k in enumerate(REGIONS):
            reg_id[regs[k]] = i
        dropped = np.zeros(len(v1), bool)
        for k in drop:
            dropped |= regs[k]
        np.savez_compressed(map_path, xyz=v1[fr].astype(np.float32), d=dv[fr].astype(np.float32),
                            region=reg_id[fr], dropped=dropped[fr], region_names=np.array(list(REGIONS)))
    out["dropped_regions"] = sorted(drop)
    out["regions_median_abs"] = {k: round(float(np.nanmedian(np.abs(dv[m]))), 3) for k, m in keep.items() if m.sum() > 50}
    for name, group in (("rigid", RIGID), ("mobile", MOBILE)):
        masks = [keep[k] for k in group if k in keep]
        out[f"{name}_regions_median_abs"] = (round(float(np.nanmedian(np.abs(dv[np.any(masks, 0)]))), 3)
                                             if masks else None)
    return out


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    ref_dir, pairs_csv, out_json = sys.argv[1:4]
    map_dir = sys.argv[4] if len(sys.argv) > 4 else None
    if map_dir:
        os.makedirs(map_dir, exist_ok=True)
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    rows = []
    with open(pairs_csv, newline="") as fh:
        pairs = list(csv.DictReader(fh))
    for p in pairs:
        drop = tuple((p.get("drop_regions") or "").split())
        rec = {"label": p["label"], "t1_a": os.path.basename(p["t1_a"]), "t1_b": os.path.basename(p["t1_b"])}
        try:
            mp = os.path.join(map_dir, re.sub(r"[^A-Za-z0-9_-]", "_", p["label"]) + "_map.npz") if map_dir else None
            rec.update(pair_agreement(p["t1_a"], p["t1_b"], ref, drop, mp))
        except Exception as e:  # recorded, never silently skipped
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("label", "rigid_regions_median_abs", "mobile_regions_median_abs",
                                                  "ref_fit_median_mm", "error")}), flush=True)
    json.dump(rows, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
