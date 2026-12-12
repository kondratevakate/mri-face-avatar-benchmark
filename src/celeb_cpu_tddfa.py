"""3DDFA-V2 on the celebrity photo-arm job list (CPU). Protocol P0, template per amendment A1.

Per image: V and V_mean (shape zeroed, expression kept), V similarity-aligned onto V_mean, the residual carried
into the canonical BFM frame, in mm. Saved as float16 chunks (private), with progress and ETA printed.

Usage (system Python with torch + the 3DDFA_V2 checkout): python src/celeb_cpu_tddfa.py --p0 OUT_DIR
Reads OUT_DIR/jobs_PRIVATE.json; writes OUT_DIR/tddfa/chunk_NNN.npz, bfm.npz, done.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_tddfa  # noqa: E402
from celeb_frames import mesh_residual  # noqa: E402
from celeb_s1_metrics import kp_vertices  # noqa: E402
from celeb_s1b_time import vertex_normals  # noqa: E402

CHUNK = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("out")
    a = ap.parse_args()
    import cv2
    jobs = json.load(open(os.path.join(a.out, "jobs_PRIVATE.json")))
    od = os.path.join(a.out, "tddfa")
    os.makedirs(od, exist_ok=True)
    fb, tddfa = run_tddfa.load("mb1_120x120.yml")
    u = np.asarray(tddfa.bfm.u, np.float64).reshape(-1, 3)
    tri = np.asarray(tddfa.tri)
    k68 = kp_vertices(np.asarray(tddfa.bfm.keypoints), len(u))
    n = vertex_normals(u, tri)
    if n[k68[30], 2] < 0:
        n = -n
    np.savez_compressed(os.path.join(od, "bfm.npz"), u=u.astype(np.float32), tri=tri.astype(np.int32),
                        normals=n.astype(np.float32), k68=k68.astype(np.int64))
    status, t0 = {}, time.time()
    for c0 in range(0, len(jobs), CHUNK):
        f = os.path.join(od, f"chunk_{c0 // CHUNK:03d}.npz")
        if os.path.exists(f) and "frame" in np.load(f).files:  # chunks from before the frame fix are redone
            for j, s in zip(*[np.load(f)[k] for k in ("j", "status")]):
                status[int(j)] = str(s)
            continue
        js, Rs, st, pars = [], [], [], []
        for job in jobs[c0:c0 + CHUNK]:
            img = cv2.imread(job["path"])
            boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1] if img is not None else []
            js.append(job["j"])
            if not boxes:
                st.append("unreadable" if img is None else "no_face")
                Rs.append(np.full((len(u), 3), np.nan, np.float16))
                pars.append(np.full(62, np.nan, np.float32))
                continue
            params, rois = tddfa(img, boxes)
            par = params[0].copy()
            pid0 = par.copy()
            pid0[12:52] = 0.0  # shape zeroed, expression kept
            V, Vm = (tddfa.recon_vers([q], rois, dense_flag=True)[0].T.astype(np.float64) for q in (par, pid0))
            Rs.append(mesh_residual(V, Vm, u / 1000.0).astype(np.float16))  # mm, BFM mean frame
            pars.append(par.astype(np.float32))
            st.append("ok")
        np.savez_compressed(f, j=np.array(js), status=np.array(st), R=np.stack(Rs), param=np.stack(pars),
                            frame="model-handed, celeb_frames.mesh_residual")
        status.update(dict(zip(js, st)))
        done = min(c0 + CHUNK, len(jobs))
        el = time.time() - t0
        print(json.dumps({"done": done, "of": len(jobs), "elapsed_min": round(el / 60, 1),
                          "eta_min": round(el / done * (len(jobs) - done) / 60, 1)}), flush=True)
    counts = {}
    for s in status.values():
        counts[s] = counts.get(s, 0) + 1
    json.dump({"preprocessing": "P0", "method": "3DDFA-V2 mb1", "n": len(jobs), "status": counts},
              open(os.path.join(od, "done.json"), "w"))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
