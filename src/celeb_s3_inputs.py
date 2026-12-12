"""Inputs for the GPU run S3 of the celebrity photo arm: the job images under anonymous names with 68 landmarks.

Takes the CPU job list, drops the reserve identities (no identity was replaced) and every image excluded by the
label check (exclusions_PRIVATE.json, including L0 images of an excluded photo), copies the rest as
jNNNNN.<ext> and writes the 3DDFA-V2 68 landmarks in original pixels for the DECA-style crop, in the same form as
the S2 inputs.

Usage (system Python with torch + the 3DDFA_V2 checkout): python src/celeb_s3_inputs.py --p0 CPU_DIR OUT_DIR
Writes OUT_DIR/inputs/{jNNNNN.*, lmk68_tddfa_px.npz, manifest_PRIVATE.json} (private: photos of real people).
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_tddfa  # noqa: E402
from celeb_s1_metrics import kp_vertices  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    ap.add_argument("out")
    a = ap.parse_args()
    import cv2
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    bad = {e["j"] for e in json.load(open(os.path.join(a.cpu, "labels", "exclusions_PRIVATE.json")))["exclude"]}
    keep = [j for j in jobs if j.get("primary", True) and j["j"] not in bad and j.get("src_j") not in bad]
    out = os.path.join(a.out, "inputs")
    os.makedirs(out, exist_ok=True)
    fb, tddfa = run_tddfa.load("mb1_120x120.yml")
    k68 = kp_vertices(np.asarray(tddfa.bfm.keypoints), 0)
    lm, man, t0 = {}, [], time.time()
    for c, j in enumerate(keep):
        name = f"j{j['j']:05d}{os.path.splitext(j['path'])[1].lower()}"
        img = cv2.imread(j["path"])
        boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1]
        if not boxes:
            man.append({"file": name, "j": j["j"], "group": j["group"], "status": "no_face"})
            continue
        params, rois = tddfa(img, boxes)
        V = tddfa.recon_vers(params, rois, dense_flag=True)[0].T
        lm[name] = V[k68, :2].astype(np.float32)
        shutil.copyfile(j["path"], os.path.join(out, name))
        man.append({"file": name, "j": j["j"], "group": j["group"], "status": "ok", "hw": list(img.shape[:2])})
        if (c + 1) % 250 == 0 or c + 1 == len(keep):
            el = time.time() - t0
            print(json.dumps({"done": c + 1, "of": len(keep),
                              "eta_min": round(el / (c + 1) * (len(keep) - c - 1) / 60, 1)}), flush=True)
    np.savez(os.path.join(out, "lmk68_tddfa_px.npz"), **lm)
    json.dump(man, open(os.path.join(out, "manifest_PRIVATE.json"), "w"))
    counts = {}
    for m in man:
        if m["status"] == "ok":
            counts[m["group"]] = counts.get(m["group"], 0) + 1
    print(json.dumps({"images": len(lm), "by_group": counts, "no_face": len(man) - len(lm),
                      "dropped": len(jobs) - len(keep)}))


if __name__ == "__main__":
    main()
