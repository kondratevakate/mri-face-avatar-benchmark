"""S1 smoke metrics and QC sheets for the celebrity photo arm (docs/PROTOCOL_photo_identity_spread.md, P0).

Usage (Python env with mediapipe):
    python -I src/celeb_s1_metrics.py --p0 LIST_JSON TDDFA_DIR MP_NPZ OUT_DIR

Writes to OUT_DIR (private):
- s1_qc_PRIVATE.png: per photo, the photo with MediaPipe landmarks, with 3DDFA V and with 3DDFA V_mean (the PI only);
- s1_residual_map.png: mean |r| per vertex drawn on the BFM mean shape (no photo pixels, no identity);
- s1_metrics.json: aggregates only.

Distances (protocol "Distances"): V is similarity-aligned onto its own V_mean; the residual is carried into the
canonical BFM frame by the similarity that maps V_mean onto the BFM mean shape. BFM coordinates are micrometres
(mean face about 155 mm wide), so residuals are reported in mm and also in units of the template's outer
inter-ocular distance (IOD), which is the cross-method unit. MediaPipe has no identity template: only pair
distances, after similarity alignment of one landmark mesh onto the other, in IOD units.
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np

IMDB = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "biometrics", "imdb-wiki", "version-unverified", "raw", "imdb_crop")
MP_EYES = (33, 263)        # MediaPipe outer eye corners
MP_CHECK = (33, 263, 1, 152)  # outer eyes, nose tip, chin
K68_EYES = (36, 45)
K68_CHECK = (36, 45, 30, 8)


def umeyama(src, dst):
    """Similarity (s, R, t) minimising |s R src + t - dst|^2."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def apply(T, X):
    s, R, t = T
    return s * X @ R.T + t


def kp_vertices(kp, n):
    kp = np.asarray(kp).ravel()
    return kp[::3] // 3 if len(kp) == 3 * 68 else kp


def draw(img, pts, color, every=1, r=1):
    out = img.copy()
    for x, y in pts[::every, :2]:
        if 0 <= x < out.shape[1] and 0 <= y < out.shape[0]:
            cv2.circle(out, (int(x), int(y)), r, color, -1)
    return out


def tile(img, size=256):
    h, w = img.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(img, (int(w * s), int(h * s)))
    canvas = np.full((size, size, 3), 255, np.uint8)
    canvas[:im.shape[0], :im.shape[1]] = im
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True)
    ap.add_argument("list_json")
    ap.add_argument("tddfa_dir")
    ap.add_argument("mp_npz")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = json.load(open(a.list_json))
    bfm = np.load(os.path.join(a.tddfa_dir, "bfm.npz"))
    u = bfm["u"].astype(np.float64)
    k68 = kp_vertices(bfm["keypoints"], len(u))
    iod_u_mm = np.linalg.norm(u[k68[K68_EYES[0]]] - u[k68[K68_EYES[1]]]) / 1000.0
    mp = np.load(a.mp_npz)

    R_mm, R_neu_mm, rows, check = [], [], [], []
    for k, p in enumerate(paths):
        z = np.load(os.path.join(a.tddfa_dir, f"p{k:03d}.npz"))
        img = cv2.imread(os.path.join(IMDB, p))
        row = [tile(img)]
        if str(mp["status"][k]) == "ok":
            row[0] = tile(draw(img, mp["L"][k], (255, 0, 0), r=1))
        if str(z["status"]) != "ok":
            rows.append(row + [tile(np.full_like(img, 200))] * 2)
            continue
        V, Vm, Vn = (z[x].astype(np.float64) for x in ("V", "V_mean", "V_mean_neu"))
        Va = apply(umeyama(V, Vm), V)
        s, Rm, _ = umeyama(Vm, u)
        R_mm.append(s * (Va - Vm) @ Rm.T / 1000.0)
        Van = apply(umeyama(V, Vn), V)
        sn, Rn, _ = umeyama(Vn, u)
        R_neu_mm.append(sn * (Van - Vn) @ Rn.T / 1000.0)
        rows.append(row + [tile(draw(img, V, (0, 160, 0), every=40)), tile(draw(img, Vm, (0, 0, 220), every=40))])
        if str(mp["status"][k]) == "ok":
            iod = np.linalg.norm(mp["L"][k][MP_EYES[0]] - mp["L"][k][MP_EYES[1]])
            d = [np.linalg.norm(V[k68[i], :2] - mp["L"][k][j]) / iod for i, j in zip(K68_CHECK, MP_CHECK)]
            check.append(d)

    cv2.imwrite(os.path.join(a.out, "s1_qc_PRIVATE.png"), np.vstack([np.hstack(r) for r in rows]))

    R = np.array(R_mm)
    a_mm = np.linalg.norm(R, axis=2).mean(1)
    a_neu_mm = np.linalg.norm(np.array(R_neu_mm), axis=2).mean(1)
    pair = [np.linalg.norm(R[i] - R[j], axis=1).mean() for i, j in itertools.combinations(range(len(R)), 2)]

    # MediaPipe pair distances in IOD units.
    ok = [k for k in range(len(paths)) if str(mp["status"][k]) == "ok"]
    mpV = {k: np.c_[mp["L"][k], mp["Z"][k]].astype(np.float64) for k in ok}
    mp_pair = []
    for i, j in itertools.combinations(ok, 2):
        Xi = apply(umeyama(mpV[i], mpV[j]), mpV[i])
        iod = np.linalg.norm(mpV[j][MP_EYES[0]] - mpV[j][MP_EYES[1]])
        mp_pair.append(np.linalg.norm(Xi - mpV[j], axis=1).mean() / iod)

    # Residual map on the BFM mean shape (frontal orthographic), no photo pixels.
    mag = np.linalg.norm(R, axis=2).mean(0)
    W = 512
    xy = u[:, :2]
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)).max() * (W - 20) + 10
    canvas = np.full((W, W, 3), 255, np.uint8)
    col = cv2.applyColorMap(np.clip(mag / np.percentile(mag, 99) * 255, 0, 255).astype(np.uint8)[:, None],
                            cv2.COLORMAP_VIRIDIS)[:, 0]
    order = np.argsort(u[:, 2])
    for v in order[::3]:
        cv2.circle(canvas, (int(xy[v, 0]), int(W - xy[v, 1])), 1, tuple(int(c) for c in col[v]), -1)
    cv2.putText(canvas, f"mean |r| per vertex, 0..{np.percentile(mag, 99):.1f} mm (viridis)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(a.out, "s1_residual_map.png"), canvas)

    def q(x):
        x = np.asarray(x, float)
        return {"n": int(len(x)), "median": round(float(np.median(x)), 3), "min": round(float(x.min()), 3),
                "max": round(float(x.max()), 3)} if len(x) else None
    res = {"preprocessing": "P0", "n_photos": len(paths), "tddfa_ok": len(R), "mediapipe_ok": len(ok),
           "bfm_iod_mm": round(iod_u_mm, 2),
           "tddfa": {"a_to_template_mm": q(a_mm), "a_to_neutral_template_mm": q(a_neu_mm),
                     "b_pair_mm": q(pair), "a_to_template_iod": q(a_mm / iod_u_mm),
                     "b_pair_iod": q(np.array(pair) / iod_u_mm)},
           "mediapipe": {"b_pair_iod": q(mp_pair)},
           "fit_check_tddfa_vs_mediapipe_2d_iod": {n: q(np.array(check)[:, c]) for c, n in
                                                    enumerate(["eye_l", "eye_r", "nose_tip", "chin"])}
           if check else None}
    json.dump(res, open(os.path.join(a.out, "s1_metrics.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
