"""Tests 1, 2, 5, nuisance model and E3 of the celebrity photo arm for FLAME-topology methods (GPU outputs).

Same definitions and functions as src/celeb_analysis.py (protocol P0, A1 to A6); only the loader differs. Each
method folder holds one npz per job image (jNNNNN.npz) with V and V_mean (5023 x 3, bundle pixels). V is
similarity-aligned onto its own V_mean over the FLAME face mask and the residual is carried into the FLAME mean
frame in mm. Distances use all vertices of the FLAME face mask (1,787), so no subsampling is needed.

Usage (system Python):
    python src/celeb_analysis_flame.py --p0 CPU_DIR GPU_OUT_DIR --labels-checked --tag labels-A6 [METHOD ...]
Writes CPU_DIR/analysis-<tag>/metrics_<method>.json (aggregates only) and flame_facefree.png.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flame_assets  # noqa: E402
from ageing_delta import region_masks  # noqa: E402
from celeb_analysis import (analyse, boot_ci, dist_rows, per_identity_ols, procrustes2d_matrix, MRI,  # noqa: E402
                            SEED, N_BOOT)
from celeb_frames import mesh_residual  # noqa: E402
from celeb_s1_metrics import umeyama, apply  # noqa: E402
from celeb_s1b_time import vertex_normals  # noqa: E402

DEFAULT_METHODS = ("deca", "mica", "smirk", "gagavatar")
EYE_R, EYE_L, MOUTH = (33, 133), (362, 263), (61, 291)


def flame_frame(F):
    """Face-mask vertices, normals, mirror map and the MRI-arm head frame (origin midway between the eye centre
    and the mouth centre, x to the subject's left, y up, z out of the face) on the FLAME mean shape, in mm."""
    from scipy.spatial import cKDTree
    e = np.load(flame_assets.MP_EMB)
    li = list(e["landmark_indices"])

    def pt(lms):
        ps = []
        for lm in lms:
            k = li.index(lm)
            ps.append((F["v"][F["f"][int(e["lmk_face_idx"][k])]] * e["lmk_b_coords"][k][:, None]).sum(0))
        return np.mean(ps, axis=0)
    er, el, mo = pt(EYE_R), pt(EYE_L), pt(MOUTH)
    eye_mid = 0.5 * (er + el)
    x = (el - er) / np.linalg.norm(el - er)
    y = eye_mid - mo
    y = y - (y @ x) * x
    y /= np.linalg.norm(y)
    H = np.stack([x, y, np.cross(x, y)])
    face = F["face"]
    u = F["v"][face]
    n = vertex_normals(F["v"], F["f"])[face]
    if n[:, 2].mean() < 0:
        n = -n
    # The FLAME mesh is not vertex-symmetric (the nearest vertex to a reflected one is about 0.9 mm away), so a
    # mirrored residual is read by inverse-distance interpolation over the 3 nearest vertices, not by an index map.
    d, mir = cKDTree(u).query(u * np.array([-1.0, 1.0, 1.0]), k=3)
    w = 1.0 / np.maximum(d, 1e-6)
    return dict(u=u, n=n, mir=mir, mir_w=(w / w.sum(1, keepdims=True)).astype(np.float32),
                head=(u - 0.5 * (eye_mid + mo)) @ H.T, iod=F["iod_mm"])


def mirror_residual(r, T):
    """Residual field of a mirrored image, reflected back onto the unmirrored mean shape."""
    return (r[T["mir"]] * T["mir_w"][:, :, None]).sum(1) * np.array([-1.0, 1.0, 1.0], np.float32)


CLOUD_K, CLOUD_ITERS = 8, 3


def place_mean_in_cloud(cloud, F, iters=30, trim=90):
    """Similarity (s, R, t) that puts the FLAME mean shape (mm) into a model-handed pixel cloud of a FLAME head
    (a template stored as an unordered or subdivided point set). Trimmed nearest-point iterations from an
    upright start; valid because the photo arm keeps |yaw| <= 20 and |pitch| <= 15 degrees."""
    from scipy.spatial import cKDTree
    X = F["v"]
    tree = cKDTree(cloud)
    rad = lambda A: np.sqrt(((A - A.mean(0)) ** 2).sum(1).mean())  # noqa: E731
    s0 = rad(cloud) / rad(X)
    T = (s0, np.eye(3), cloud.mean(0) - s0 * X.mean(0))
    for _ in range(iters):
        d, nn = tree.query(apply(T, X))
        keep = d <= np.percentile(d, trim)
        T = umeyama(X[keep], cloud[nn[keep]])
    d, _ = tree.query(apply(T, X))
    # mm. A correct placement leaves about the point spacing of the cloud: 2.0 mm at the median on LAM's 20,018
    # points (2.4 at most on 60 photographs, where the placed outer eye corners sit within 0.03 IOD of LAM's own
    # landmarks at the median, 0.07 at most).
    if np.median(d) / T[0] > 4.0:
        raise ValueError(f"FLAME mean does not fit the template cloud (median {np.median(d) / T[0]:.1f} mm)")
    return T


def cloud_residual(V, Vm, F):
    """Identity residual for a method whose V is a point cloud without vertex correspondence (Gaussian centres:
    UIKA, LAM). V and V_mean are in image pixels. V_mean is either the FLAME template as a mesh (5,023 vertices,
    UIKA) or a FLAME head as a point set (LAM); in the second case the FLAME mean is first placed into it.
    Both clouds are read at the template's face vertices as the mean of the CLOUD_K nearest points; a similarity
    of the V readings onto the template readings is removed (as Umeyama does for the mesh methods) and the
    reading repeated, CLOUD_ITERS times. Only the component across the surface is kept. Returns the residual at
    the face vertices in the FLAME mean frame (mm) and the median distance from a face vertex to the nearest
    centre in units of the outer inter-ocular distance (a coverage check)."""
    from scipy.spatial import cKDTree
    from celeb_frames import to_model_handedness, mean_frame
    face = F["face"]
    V, Vm = to_model_handedness(V), to_model_handedness(Vm)
    if len(Vm) == len(F["v"]):
        s, Rm, _ = mean_frame(Vm[face], F["v"][face])           # px -> mm
        to_mm = lambda r: s * r @ Rm.T  # noqa: E731
        mesh_px, Tm = Vm, Vm[face]
    else:
        si, Ri, ti = place_mean_in_cloud(Vm, F)                 # mm -> px
        to_mm = lambda r: (r @ Ri) / si  # noqa: E731
        mesh_px = apply((si, Ri, ti), F["v"])
        _, nn = cKDTree(Vm).query(mesh_px[face], k=CLOUD_K)
        Tm = Vm[nn].mean(1)
        s = 1.0 / si
    P = V
    for _ in range(CLOUD_ITERS):
        d, nn = cKDTree(P).query(Tm, k=CLOUD_K)
        P = apply(umeyama(P[nn].mean(1), Tm), P)
    d, nn = cKDTree(P).query(Tm, k=CLOUD_K)
    Q = P[nn].mean(1)
    # Keep the component across the surface only. A cloud has no correspondence, so the component along the
    # surface is where the nearest centres happen to lie (0.26 mm between two samplings of one surface in the
    # test), not shape.
    nv = vertex_normals(mesh_px, F["f"])[face]
    r = ((Q - Tm) * nv).sum(1, keepdims=True) * nv
    return to_mm(r), float(np.median(d[:, 0]) * s / F["iod_mm"])


def load_method(folder, n_jobs, F):
    face = F["face"]
    R = np.full((n_jobs, len(face), 3), np.nan, np.float32)
    ok = np.zeros(n_jobs, bool)
    secs, status = [], {}
    for f in sorted(glob.glob(os.path.join(folder, "j*.npz"))):
        j = int(os.path.splitext(os.path.basename(f))[0][1:])
        z = np.load(f)
        st = str(z["status"])
        status[st] = status.get(st, 0) + 1
        if st != "ok":
            continue
        if (len(status) and sum(v for k, v in status.items() if k == "ok") % 250 == 0):
            print(json.dumps({"loaded": int(status["ok"]), "folder": os.path.basename(folder)}), flush=True)
        V, Vm = z["V"].astype(np.float64), z["V_mean"].astype(np.float64)
        if len(V) == len(F["v"]):
            R[j] = mesh_residual(V, Vm, F["v"], face)
        else:  # Gaussian centres without vertex correspondence
            R[j], gap = cloud_residual(V, Vm, F)
            status["cloud_gap_iod_max"] = max(status.get("cloud_gap_iod_max", 0.0), round(gap, 4))
        ok[j] = True
        secs.append(float(z["runtime_s"]))
    return R, ok, status, (float(np.median(secs)) if secs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    ap.add_argument("gpu_out")
    ap.add_argument("methods", nargs="*", default=list(DEFAULT_METHODS))
    ap.add_argument("--labels-checked", action="store_true")
    ap.add_argument("--exclusions", default="exclusions_PRIVATE.json")
    ap.add_argument("--tag", default="labels-A6")
    ap.add_argument("--allow-partial", action="store_true", help="dry runs on a few identities")
    ap.add_argument("--only-jobs-of", default=None,
                    help="restrict every method to the images another method folder has (paired comparisons with "
                         "a method that ran on a subset)")
    a = ap.parse_args()
    out = os.path.join(a.cpu, f"analysis-{a.tag}" if a.labels_checked else "analysis")
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    mp = np.load(os.path.join(a.cpu, "mediapipe_PRIVATE.npz"))
    F = flame_assets.load()
    T = flame_frame(F)
    regs = region_masks(T["head"])
    mri = json.load(open(MRI))["simon_fixed_effect"]
    base_ok = mp["status"] == "ok"
    n_excl = 0
    if a.labels_checked:
        bad = {e["j"] for e in json.load(open(os.path.join(a.cpu, "labels", a.exclusions)))["exclude"]}
        for j in jobs:
            if j["j"] in bad or j.get("src_j") in bad:
                base_ok[j["j"]] = False
        n_excl = len(bad)
    if a.only_jobs_of:
        have = {int(os.path.basename(f)[1:6]) for f in glob.glob(os.path.join(a.gpu_out, a.only_jobs_of, "j*.npz"))
                if str(np.load(f)["status"]) == "ok"}
        for j in jobs:
            if j["group"] == "id" and j["j"] not in have:
                base_ok[j["j"]] = False
    pose_sum = np.abs(mp["pose"][:, 0]) + np.abs(mp["pose"][:, 1])
    kin_all = np.array([j["j"] for j in jobs if j["group"] in ("sib", "twin", "str") and base_ok[j["j"]]])
    thr = float(np.percentile(pose_sum[kin_all], 90))  # A3, same threshold as the CPU methods
    summary = {}
    for m in a.methods:
        folder = os.path.join(a.gpu_out, m)
        if not glob.glob(os.path.join(folder, "j*.npz")):
            print(json.dumps({m: "no outputs yet"}))
            continue
        R, mok, status, sec = load_method(folder, len(jobs), F)
        ok = base_ok & mok
        idj = np.array([j["j"] for j in jobs if j["group"] == "id" and j["primary"] and ok[j["j"]]])
        who = np.array([jobs[j]["id"] for j in idj])
        if len(set(who)) < 3 and not a.allow_partial:
            raise ValueError(f"{m}: only {len(set(who))} identities with outputs")
        age = np.array([jobs[j]["age"] for j in idj], float)
        yaw, pitch = mp["pose"][idj, 0].astype(float), mp["pose"][idj, 1].astype(float)
        bs = mp["blendshapes"][idj][:, 1:].astype(float)
        frontal = pose_sum[idj] <= thr
        rng = np.random.default_rng(SEED)

        def dfun(i, j, mirror, R=R):
            rj = mirror_residual(R[j], T) if mirror else R[j]
            return float(np.linalg.norm(R[i] - rj, axis=1).mean())
        extra = {"l0": {}, "sib": [], "twin": [], "str": []}
        for j in jobs:
            if j["group"] == "l0" and j["primary"] and ok[j["j"]] and ok[j["src_j"]]:
                extra["l0"].setdefault(j["id"], []).append(dfun(j["src_j"], j["j"], j["pert"] == "mirror"))
        for g in ("sib", "twin", "str"):
            by = {}
            for j in jobs:
                if j["group"] == g:
                    by.setdefault(j["pair"], {})[j["side"]] = j["j"]
            extra[g] = np.array([dfun(p["a"], p["b"], False) for p in by.values() if ok[p["a"]] and ok[p["b"]]])
        D = dist_rows(R, idj, idj)
        a_t = np.linalg.norm(R[idj], axis=2).mean(1)
        r, per = analyse(m, "mm", D, who, age, (yaw, pitch, bs), extra, a_t, rng, frontal)
        ids = list(dict.fromkeys(who))
        r["a_to_template"] = boot_ci([np.median(a_t[who == w]) for w in ids], rng, np.median)
        r["flame_iod_mm"] = round(T["iod"], 2)
        r["status_counts"], r["s_per_image_median"] = status, sec
        # H3: paired difference of per-identity rank-1 against the 2D-landmark baseline on the same photos
        Dm = procrustes2d_matrix(mp["L"], idj)
        nn2 = np.where(~np.eye(len(idj), dtype=bool), Dm, np.inf).argmin(1)
        r1_2d = np.array([np.mean(who[nn2][who == w] == w) for w in ids])
        r["H3_rank1_minus_2d"] = boot_ci(np.array(per["rank1"]) - r1_2d, rng)
        # test 5
        dn = np.einsum("pvk,vk->pv", R[idj].astype(np.float64), T["n"])
        expr = np.linalg.norm(bs, axis=1)
        t5 = {}
        for g, mk in regs.items():
            y_all = dn[:, mk].mean(1)

            def f_proto(w, y_all=y_all):
                k = who == w
                return y_all[k], np.c_[np.ones(k.sum()), age[k] / 10.0, np.abs(yaw[k]) / 10.0,
                                       np.abs(pitch[k]) / 10.0, expr[k]]
            t5[g] = {"n_vertices": int(mk.sum()),
                     "slope_mm_per_decade_protocol_model": boot_ci(per_identity_ols(f_proto, ids)[:, 1], rng),
                     "mri_beta_mm_per_decade": round(mri[g]["beta_mm_per_decade"], 3)}
        est = {g: v["slope_mm_per_decade_protocol_model"] for g, v in t5.items()}
        r["test5_ageing"] = {"regions": t5,
                             "regions_sign_agree_with_mri": int(sum(
                                 v is not None and np.sign(v[0]) == np.sign(t5[g]["mri_beta_mm_per_decade"])
                                 for g, v in est.items())), "of": len(t5)}
        r["status"] = (f"labels checked ({a.tag}): {n_excl} identity photos excluded; A2 flags not in"
                       if a.labels_checked else "labels NOT checked")
        r["n_boot"], r["seed"] = N_BOOT, SEED
        r["per_identity"]["rank1_2d_same_photos"] = [round(float(x), 4) for x in r1_2d]
        json.dump(r, open(os.path.join(out, f"metrics_{m}.json"), "w"), indent=1)
        summary[m] = {"n_photos": r["n_photos"], "n_identities": r["n_identities"], "rank1": r["test1"]["rank1"],
                      "chance": r["test1"]["rank1_chance"], "ratio": r["spread"]["d_ratio_c_over_b"],
                      "ladder": {k: (v[0] if v else None) for k, v in r["ladder_median"].items()},
                      "E3": r["nuisance_model"]["intercept_E3_noise_floor"], "H3": r["H3_rank1_minus_2d"],
                      "age_sign_agree": r["test5_ageing"]["regions_sign_agree_with_mri"], "status": status}
    print(json.dumps(summary, indent=1))
    print(json.dumps({"regions_n_vertices": {g: int(mk.sum()) for g, mk in regs.items()}}))


if __name__ == "__main__":
    main()
