"""Amendment A2 inputs: level C point samples on the MRI face mask, written OUTSIDE the scan folder.

Repeats exactly the level C steps of src/evaluate.py (known camera, depth offset, similarity ICP, signed distance)
with the same functions, for one view per scan, and saves for every model of a variant the predicted points that
fall in the MRI face mask: sample_world (nearest MRI vertex, world mm), signed_error (mm), o, H. Those are the
inputs of src/forehead_profile.py. Nothing in the scan folder is written, so evaluation results stay untouched.
Usage: python a2_dump.py OUT_DIR VIEW VARIANT SCAN_DIR [...]   (VARIANT like ext:deca_noeye; for UIKA and LAM the A2
run uses ext:uika_op05 / ext:lam_op05 = Gaussian centres with opacity >= 0.5, the PI 2026-11-14)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evaluate import (Target, face_mask, fit_depth_offset, lift_known_camera, resolve_variant,  # noqa: E402
                      similarity_icp)


def dump_scan(scan, view, variant, out_dir):
    pdir, models = resolve_variant(variant)
    pth = os.path.join(scan, pdir, view + ".npz")
    if not os.path.exists(pth):
        return {"scan": os.path.basename(scan), "variant": variant, "status": "not_run"}
    pred = np.load(pth)
    if str(pred["status"]) != "ok":
        return {"scan": os.path.basename(scan), "variant": variant, "status": str(pred["status"])}
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    tgt = Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    o, H = mesh["o"], mesh["H"]
    face, _ = face_mask(tgt.v, o, H)
    cam = np.load(os.path.join(scan, "views", view + ".npz"))
    if "img_A" in cam.files:
        raise ValueError("photo views are not supported here")
    R, t, f, size = cam["R"], cam["t"], float(cam["f"]), int(cam["size"])
    written = []
    for model, key in models:
        if key not in pred.files:
            written.append({"model": model, "status": f"missing key {key}"})
            continue
        P0 = lift_known_camera(pred[key].astype(np.float64), R, t, f, size, o)
        PB, _ = fit_depth_offset(P0, R[2], tgt)
        PC, _, _ = similarity_icp(PB, tgt)
        dC, jC = tgt.signed(PC)
        keep = face[jC]
        name = f"{os.path.basename(scan)}__{model}__{view}.npz"
        np.savez_compressed(os.path.join(out_dir, name), sample_world=tgt.v[jC[keep]], signed_error=dC[keep], o=o, H=H)
        written.append({"model": model, "file": name, "n": int(keep.sum()),
                        "median_abs_face": float(np.median(np.abs(dC[keep]))) if keep.any() else None})
    return {"scan": os.path.basename(scan), "variant": variant, "status": "ok", "written": written}


def main():
    out_dir, view, variant, scans = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out_dir, exist_ok=True)
    for s in scans:
        print(json.dumps(dump_scan(s.rstrip("/"), view, variant, out_dir)), flush=True)


if __name__ == "__main__":
    main()
