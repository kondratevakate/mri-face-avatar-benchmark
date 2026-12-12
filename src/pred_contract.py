"""Output contract for every reconstruction method (local or run on GCP), checked before evaluation.

One file per rendered view: <scan>/pred_<method>/<view>.npz with
  status    str: "ok", "no_face" or "error:<ExceptionName>" (never silently missing: a view without a file is an error)
  V         (n, 3) float32, required when ok: vertices in ORIGINAL render pixels (x right, y down, origin at the top-left
            pixel corner as in OpenCV), z = relative depth in the same pixel units, positive toward the viewer.
            Only differences of z are used (evaluate.lift_known_camera removes the median).
  V_cam_mm  (n, 3) float32, optional: the method's own METRIC mesh in OpenCV camera coordinates (x right, y down,
            z forward, mm), placed with the method's own camera. Present only for methods that claim metric output
            (MICA, Pixel3DMM tracking). Enables level A (no fitting at all).
  faces     (m, 3) int32, optional: triangles, once per method in <scan>/pred_<method>/_topology.npz instead.
  method, method_version, runtime_s, peak_gpu_mem_mb: provenance (str / float); peak memory from
            torch.cuda.max_memory_allocated, or -1 on CPU.
Usage: python pred_contract.py SCAN_DIR METHOD   (prints a summary, exits 1 on any violation)
"""
import json
import os
import sys

import numpy as np

STATUS_OK = "ok"


def check_view(npz, size):
    """Return a list of violations for one prediction file (empty list = valid)."""
    z = np.load(npz)
    if "status" not in z.files:
        return ["missing status"]
    st = str(z["status"])
    if st != STATUS_OK:
        return [] if st == "no_face" or st.startswith("error:") else [f"unknown status {st!r}"]
    errs = []
    if "V" not in z.files:
        return ["status ok but no V"]
    V = z["V"]
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 50:
        errs.append(f"V shape {V.shape}")
    elif not np.isfinite(V).all():
        errs.append("V not finite")
    else:
        lo, hi = V[:, :2].min(0), V[:, :2].max(0)
        if (hi < 0).any() or (lo > size).any():
            errs.append("V entirely outside the image")
        span = np.ptp(V[:, :2], 0)
        if span.min() < 5:
            errs.append("V spans < 5 px (wrong units?)")
    if "V_cam_mm" in z.files:
        C = z["V_cam_mm"]
        if C.shape != V.shape or not np.isfinite(C).all():
            errs.append("V_cam_mm shape or values")
        elif not (20 < np.ptp(C[:, 0]) < 400):
            errs.append("V_cam_mm width not in 20-400 mm (metres instead of mm?)")
        elif np.median(C[:, 2]) <= 0:
            errs.append("V_cam_mm behind the camera")
    for k in ("method", "method_version"):
        if k not in z.files:
            errs.append(f"missing {k}")
    return errs


def check_method(scan, method):
    meta = json.load(open(os.path.join(scan, "meta.json")))
    size = int(meta["size"])
    pdir = os.path.join(scan, f"pred_{method}")
    out = {"views": len(meta["views"]), "ok": 0, "no_face": 0, "error": 0, "missing": 0, "violations": {}}
    for vm in meta["views"]:
        f = os.path.join(pdir, vm["name"] + ".npz")
        if not os.path.exists(f):
            out["missing"] += 1
            continue
        errs = check_view(f, size)
        if errs:
            out["violations"][vm["name"]] = errs
            continue
        st = str(np.load(f)["status"])
        out["ok" if st == STATUS_OK else "no_face" if st == "no_face" else "error"] += 1
    return out


def main():
    scan, method = sys.argv[1], sys.argv[2]
    out = check_method(scan, method)
    print(json.dumps(out))
    sys.exit(1 if out["missing"] or out["violations"] else 0)


if __name__ == "__main__":
    main()
