"""S1/S3 of the celebrity photo arm: 3DDFA-V2 on IMDB-WIKI photos (docs/PROTOCOL_photo_identity_spread.md, P0).

Templates saved per photo, both with the method's own pose and scale:
- V_mean:     the 40 shape coefficients set to zero, the 10 expression coefficients kept (the protocol's
              definition: identity zeroed, same expression, pose and camera);
- V_mean_neu: shape and expression set to zero (the MRI arm's 3DDFA template, src/run_tddfa.py), for reference.

Usage (system Python with torch + the 3DDFA_V2 checkout, see src/run_tddfa.py):
    python src/celeb_s1_tddfa.py --p0 LIST_JSON OUT_DIR
LIST_JSON: list of photo paths relative to the imdb_crop folder. OUT_DIR is private.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_tddfa  # noqa: E402

IMDB = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "biometrics", "imdb-wiki", "version-unverified", "raw", "imdb_crop")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("list_json")
    ap.add_argument("out")
    a = ap.parse_args()
    import cv2
    os.makedirs(a.out, exist_ok=True)
    paths = json.load(open(a.list_json))
    t0 = time.time()
    fb, tddfa = run_tddfa.load("mb1_120x120.yml")
    t_load = time.time() - t0
    np.savez_compressed(os.path.join(a.out, "bfm.npz"), tri=np.asarray(tddfa.tri, np.int32),
                        u=np.asarray(tddfa.bfm.u, np.float32).reshape(-1, 3),
                        keypoints=np.asarray(tddfa.bfm.keypoints, np.int64))
    counts, times = {"ok": 0, "no_face": 0, "unreadable": 0}, []
    for k, p in enumerate(paths):
        t1 = time.time()
        name = f"p{k:03d}"
        img = cv2.imread(os.path.join(IMDB, p))
        if img is None:
            counts["unreadable"] += 1
            np.savez_compressed(os.path.join(a.out, name + ".npz"), status="unreadable", photo=p)
            continue
        boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1]
        if not boxes:
            counts["no_face"] += 1
            np.savez_compressed(os.path.join(a.out, name + ".npz"), status="no_face", photo=p)
            continue
        params, rois = tddfa(img, boxes)
        par = params[0]
        p_id0, p_neu = par.copy(), par.copy()
        p_id0[12:52] = 0.0  # shape zeroed, expression kept
        p_neu[12:] = 0.0    # shape and expression zeroed
        V, Vm, Vn = (tddfa.recon_vers([q], rois, dense_flag=True)[0].T.astype(np.float32)
                     for q in (par, p_id0, p_neu))
        np.savez_compressed(os.path.join(a.out, name + ".npz"), status="ok", photo=p, V=V, V_mean=Vm,
                            V_mean_neu=Vn, param=par.astype(np.float32), roi_box=np.asarray(rois[0], np.float32),
                            det_score=float(boxes[0][4]), img_hw=np.array(img.shape[:2]))
        counts["ok"] += 1
        times.append(time.time() - t1)
    print(json.dumps({**counts, "load_s": round(t_load, 1),
                      "s_per_photo_median": round(float(np.median(times)), 3) if times else None}))


if __name__ == "__main__":
    main()
