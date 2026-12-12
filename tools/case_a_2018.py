"""Case A target check: the same level-C placed predictions (fitted to the 2022 thick-slice MRI skin) measured
against the PI's 1 mm 2018 skin, surface-aligned to 2022 (tools/surface_align.py), on the upper face only (the 2018
field of view ends at the nasal bridge). If the two targets give similar errors, the coarse 2022 skin is not what
drives the Case A numbers on these regions.

Usage: python tools/case_a_2018.py SCAN T1_2018 MESH_CONFIG_2018 OUT_JSON variant [variant ...]
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402
import mrirender as mr  # noqa: E402
import surface_align as sa  # noqa: E402
from ageing_delta import to_head  # noqa: E402

UPPER = ["forehead", "temples", "periorbital"]


def distances_to(points, v, n, max_gap=sa.MAX_GAP_MM):
    """Signed point-to-plane distance from points to a surface (vertices v, normals n); NaN beyond max_gap."""
    d, j = cKDTree(v).query(points, workers=-1)
    s = np.einsum("ij,ij->i", n[j], points - v[j])
    s[d > max_gap] = np.nan
    return s


def main():
    scan, t1, cfg, out = sys.argv[1:5]
    variants = sys.argv[5:]
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    o, H = mesh["o"], mesh["H"]
    tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    face, regs = ev.face_mask(tgt.v, o, H)
    v18, f18 = mr.head_mesh(t1, cfg)
    R, t, res, _ = sa.align(v18, tgt.v, lambda x: to_head(x, o, H)[:, 1] > sa.SCALP_Y_MM)
    v18 = v18 @ R.T + t
    n18 = mr.vertex_normals(v18, f18)
    meta = json.load(open(os.path.join(scan, "meta.json")))
    rows = {"alignment_scalp_trimmed_residual_mm": res, "regions": UPPER, "methods": {}}
    for variant in variants:
        pdir, models = ev.resolve_variant(variant)
        m22, m18 = [], []
        for vm in meta["views"]:
            p = os.path.join(scan, pdir, vm["name"] + ".npz")
            if not os.path.exists(p) or str(np.load(p)["status"]) != "ok":
                continue
            cam = np.load(os.path.join(scan, "views", vm["name"] + ".npz"))
            pred = np.load(p)
            V = ev.photo_to_render(pred[models[0][1]].astype(np.float64), cam["img_A"].astype(np.float64))
            P0 = ev.lift_known_camera(V, cam["R"], cam["t"], float(cam["f"]), int(cam["size"]), o)
            PB, _ = ev.fit_depth_offset(P0, cam["R"][2], tgt)
            PC, _, _ = ev.similarity_icp(PB, tgt)
            d22, j = tgt.signed(PC)
            up = np.zeros(len(PC), bool)
            for g in UPPER:
                up |= regs[g][j]
            d18 = distances_to(PC, v18, n18)
            k = up & np.isfinite(d18)
            if k.sum() > 50:
                m22.append(float(np.median(np.abs(d22[k]))))
                m18.append(float(np.median(np.abs(d18[k]))))
        if m22:
            rows["methods"][models[0][0]] = {"n_photos": len(m22), "upper_face_vs_2022_mm": float(np.median(m22)),
                                             "upper_face_vs_2018_mm": float(np.median(m18))}
            print(json.dumps({models[0][0]: rows["methods"][models[0][0]]}), flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
