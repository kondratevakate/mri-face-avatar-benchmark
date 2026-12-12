"""Same-session skin-surface agreement across contrasts in IXI (test-retest floor without repeated T1).

For each sampled subject: skin meshes from T1, T2 and PD (mesh config MESH_CONFIG, all continuous-intensity inputs).
T2 and PD share one geometry (checked per subject: identical affine and shape), so T2 vs PD is compared as
acquired (contrast and threshold only). T1 vs T2 is compared as acquired and after rigid trimmed ICP on the whole
head (removes motion between series). Distances: signed, along the reference normal, on the face = anterior
FACE_DEPTH_MM of the head (RAS +y), points without a counterpart within 10 mm are missing, never zero.
Subjects are taken evenly spaced in ID order within each site (not chosen by quality); scans failing the face
presence check (anterior-inferior head fraction < FACE_MIN, calibrated 2026-11-06) are reported and skipped.
Usage (registration-env): python ixi_contrast_agreement.py OUT_JSON N_PER_SITE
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

DATA = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")  # VM: export DATA_ROOT to the mirrored data tree
IXI = os.path.join(DATA, "datasets", "neuroimaging", "ixi", "version-unverified", "raw")
MESH_CONFIG = "t1_v1"
FACE_DEPTH_MM = 60.0
FACE_MIN = 0.12  # face-intact scans 0.15-0.37, defaced 0.04-0.09 (calibration 2026-11-06)


def face_fraction(path):
    import nibabel as nib
    from scipy import ndimage as ndi
    img = nib.as_closest_canonical(nib.load(path))
    d = np.asarray(img.dataobj, np.float32)
    m = ndi.gaussian_filter(d, 1) > 0.15 * np.percentile(d, 99)
    ny, nz = m.shape[1], m.shape[2]
    return float(m[:, 2 * ny // 3:, : nz // 3].mean())


def rigid_icp(P, tree, V, it=40):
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


def signed_map(ref_v, ref_f, P):
    """Face points of P (anterior FACE_DEPTH_MM) and their signed distance to the reference surface; NaN where
    there is no counterpart within 10 mm (missing, never zero)."""
    n = mr.vertex_normals(ref_v, ref_f)
    tree = cKDTree(ref_v)
    q = P[P[:, 1] > ref_v[:, 1].max() - FACE_DEPTH_MM]
    dist, j = tree.query(q, workers=-1)
    d = np.einsum("ij,ij->i", n[j], q - ref_v[j])
    d[dist >= 10] = np.nan
    return q, d


def agreement(ref_v, ref_f, P, keep=None, name=""):
    q, d = signed_map(ref_v, ref_f, P)
    if keep is not None:
        keep[name] = (q.astype(np.float32), d.astype(np.float32))
    d = d[np.isfinite(d)]
    return {"median_abs": float(np.median(np.abs(d))), "p90_abs": float(np.quantile(np.abs(d), 0.9)),
            "median_signed": float(np.median(d)), "n": int(len(d))}


def main():
    import nibabel as nib
    out, n_per = sys.argv[1], int(sys.argv[2])
    t1s = sorted(glob.glob(os.path.join(IXI, "**", "IXI*-T1.nii.gz"), recursive=True))
    by_site = {}
    for p in t1s:
        site = re.search(r"IXI\d+-([A-Za-z]+)-", os.path.basename(p)).group(1)
        by_site.setdefault(site, []).append(p)
    rows = []
    for site, lst in sorted(by_site.items()):
        for p in [lst[i] for i in np.linspace(0, len(lst) - 1, n_per).round().astype(int)]:
            sid = os.path.basename(p).split("-")[0]
            rec = {"id": sid, "site": site}
            try:
                p2, pd = (glob.glob(os.path.join(IXI, "**", f"{sid}-*-{m}.nii.gz"), recursive=True) for m in ("T2", "PD"))
                if not p2 or not pd:
                    rec["status"] = "missing_T2_or_PD"
                    rows.append(rec)
                    continue
                ff = face_fraction(p)
                rec["face_fraction"] = ff
                if ff < FACE_MIN:
                    rec["status"] = "no_face"
                    rows.append(rec)
                    continue
                i2, ip = nib.load(p2[0]), nib.load(pd[0])
                rec["t2_pd_same_geometry"] = bool(np.allclose(i2.affine, ip.affine) and i2.shape == ip.shape)
                v1, f1 = mr.head_mesh(p, MESH_CONFIG)
                v2, f2 = mr.head_mesh(p2[0], MESH_CONFIG)
                vp, _ = mr.head_mesh(pd[0], MESH_CONFIG)
                maps = {}
                rec["T2_vs_PD_as_acquired"] = agreement(v2, f2, vp, maps, "T2_vs_PD_as_acquired")
                rec["T1_vs_T2_as_acquired"] = agreement(v1, f1, v2, maps, "T1_vs_T2_as_acquired")
                rec["T1_vs_T2_rigid"] = agreement(v1, f1, rigid_icp(v2, cKDTree(v1), v1), maps, "T1_vs_T2_rigid")
                np.savez_compressed(os.path.splitext(out)[0] + f"_{sid}_maps.npz",
                                    **{f"{k}_xyz": v[0] for k, v in maps.items()},
                                    **{f"{k}_d": v[1] for k, v in maps.items()})
                rec["status"] = "ok"
            except Exception as e:  # noqa: BLE001 - per subject, recorded
                rec["status"] = f"error:{type(e).__name__}"
            rows.append(rec)
            print(json.dumps({k: (round(v["median_abs"], 2) if isinstance(v, dict) else v) for k, v in rec.items()}), flush=True)
    json.dump(rows, open(out, "w"), indent=1)
    ok = [r for r in rows if r["status"] == "ok"]
    for k in ("T2_vs_PD_as_acquired", "T1_vs_T2_as_acquired", "T1_vs_T2_rigid"):
        v = [r[k]["median_abs"] for r in ok]
        print(json.dumps({"pair": k, "subjects": len(v), "median_of_median_abs": float(np.median(v)) if v else None,
                          "iqr": [float(np.quantile(v, .25)), float(np.quantile(v, .75))] if v else None}))


if __name__ == "__main__":
    main()
