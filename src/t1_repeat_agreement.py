"""Noise floor of the MRI skin surface: two T1 runs of the same SIMON session (minutes apart, same contrast).
Rigid trimmed ICP of run-2 onto run-1 (removes head motion), then signed point-to-plane distance on the face
(anterior 60 mm of the head, RAS +y). Prints per-session aggregates.

Region split (2026-11-06): run-1 is placed in the reference head frame by rigid ICP onto the reference mesh (same
person; only used to label vertices) and the regions of ageing_delta.REGIONS are grouped into RIGID (forehead,
temples, nose: bone close under the skin) and MOBILE (periorbital, lips, chin: eyelids, mouth and jaw posture);
cheeks are reported on their own. This gives the noise floor per region that the ageing map is compared against.

Usage: python t1_repeat_agreement.py REF_MESH_DIR [OUT_JSON [SES ...]]   (REF_MESH_DIR holds mesh.npz of the
reference row; SES limits the run to those sessions, e.g. ses-012). Per session writes <OUT>_<ses>_map.npz (run-1
face points, RAS, and the signed distance to motion-corrected run-2) for the QC sheet."""
import glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mrirender as mr
from ageing_delta import REGIONS, region_masks
RIGID, MOBILE = ("forehead", "temples", "nose"), ("periorbital", "lips", "chin")
DATA = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")  # VM: export DATA_ROOT to the mirrored data tree
B = os.path.join(DATA, "brain_images", "SIMON_data", "SIMON_BIDS")
if len(sys.argv) < 2:
    sys.exit(__doc__)
REF = np.load(os.path.join(sys.argv[1], "mesh.npz"))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "projects", "mri-face-avatar-benchmark",
                                                          "session-qc-20261106", "t1_repeat_agreement.json")
REF_V = REF["v_world"].astype(np.float64)
REF_TREE = cKDTree(REF_V)
assert set(RIGID + MOBILE) <= set(REGIONS)
def rigid_icp(P, tree, V, it=40):
    Q = P.copy()
    for _ in range(it):
        Qs = Q[::3]; _, j = tree.query(Qs, workers=-1); q = V[j]; r = np.linalg.norm(Qs - q, axis=1); k = r <= np.quantile(r, 0.9)
        a, b = Qs[k], q[k]; ma, mb = a.mean(0), b.mean(0); U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = U @ D @ Vt; Q = (Q - ma) @ Rm.T + mb
    return Q
rows = []
ONLY = set(sys.argv[3:])
for r2 in sorted(glob.glob(os.path.join(B, "*", "*", "anat", "*run-2*_T1w.nii.gz"))):
    r1 = r2.replace("run-2", "run-1")
    if not os.path.exists(r1): continue
    ses = r2.split(os.sep)[-3]
    if ONLY and ses not in ONLY: continue
    try:
        v1, f1 = mr.head_mesh(r1, "t1_v1"); v2, _ = mr.head_mesh(r2, "t1_v1")
    except Exception as e:
        rows.append({"ses": ses, "error": type(e).__name__}); continue
    n1 = mr.vertex_normals(v1, f1); tree = cKDTree(v1)
    front = lambda v: v[:, 1] > v1[:, 1].max() - 60
    P = rigid_icp(v2, tree, v1)  # whole head, motion removed
    out = {"ses": ses}
    for lab, Q in (("as_acquired", v2), ("rigid", P)):
        q = Q[front(Q)]; _, j = tree.query(q, workers=-1); d = np.einsum("ij,ij->i", n1[j], q - v1[j])
        out[lab] = {"median_abs": round(float(np.median(np.abs(d))), 2), "p90_abs": round(float(np.quantile(np.abs(d), .9)), 2), "median_signed": round(float(np.median(d)), 2)}
    # per region, on run-1 vertices: distance from each run-1 vertex to the motion-corrected run-2 surface
    v1_ref = rigid_icp(v1 - v1.mean(0) + REF_V.mean(0), REF_TREE, REF_V)  # run-1 in the reference frame (labels)
    fit = float(np.median(REF_TREE.query(v1_ref, workers=-1)[0]))
    out["ref_fit_median_mm"] = round(fit, 2)
    if fit > 3.0:  # labels unreliable: say so, keep the global numbers
        out["regions_error"] = "reference fit failed"
        rows.append(out); print(json.dumps(out), flush=True); continue
    h1 = (v1_ref - REF["o"]) @ REF["H"].T  # H rows = head axes
    regs = region_masks(h1)
    _, j2 = cKDTree(P).query(v1, workers=-1)
    dv = np.einsum("ij,ij->i", n1, P[j2] - v1)
    dv[np.abs(dv) > 15] = np.nan
    fr = front(v1)
    np.savez_compressed(os.path.splitext(OUT)[0] + f"_{ses}_map.npz", xyz=v1[fr].astype(np.float32),
                        d=dv[fr].astype(np.float32))
    reg = {k: round(float(np.nanmedian(np.abs(dv[m]))), 3) for k, m in regs.items() if m.sum() > 50}
    out["regions_median_abs"] = reg
    out["rigid_regions_median_abs"] = round(float(np.nanmedian(np.abs(dv[np.any([regs[k] for k in RIGID], 0)]))), 3)
    out["mobile_regions_median_abs"] = round(float(np.nanmedian(np.abs(dv[np.any([regs[k] for k in MOBILE], 0)]))), 3)
    rows.append(out); print(json.dumps(out), flush=True)
json.dump(rows, open(OUT, "w"), indent=1)
ok = [r for r in rows if "rigid" in r]
okr = [r for r in ok if "regions_median_abs" in r]
print(json.dumps({"sessions": len(rows), "ok": len(ok), "median_of_median_abs_rigid": float(np.median([r["rigid"]["median_abs"] for r in ok])),
                  "median_of_p90_rigid": float(np.median([r["rigid"]["p90_abs"] for r in ok])),
                  "regions_ok": len(okr), "rigid_regions": float(np.median([r["rigid_regions_median_abs"] for r in okr])),
                  "mobile_regions": float(np.median([r["mobile_regions_median_abs"] for r in okr])),
                  "per_region": {k: float(np.median([r["regions_median_abs"][k] for r in okr if k in r["regions_median_abs"]]))
                                 for k in REGIONS}}))
