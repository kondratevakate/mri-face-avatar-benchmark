"""Shared helpers for the GPU runners (run on the GCP VM, one conda env per method).

Bundle layout (made locally by src/export_bundle.py, uploaded by the PI):
  <bundle>/<scan>/views/<view>.png          512 x 512 renders
  <bundle>/<scan>/landmarks.npz             names, lm68 (n x 68 x 2 px, 3DDFA_V2, NaN if none), status,
                                            mp478 (n x 478 x 2 px, MediaPipe, NaN if none), f_px (n,), size
Every runner writes <bundle>/<scan>/pred_<method>/<view>.npz following src/pred_contract.py and never skips a
view silently: a failure is written as status "error:<Exception>" and the run continues.
"""
import json
import os
import pickle
import re
import time
import types
import traceback

import numpy as np

# Checkpoints that need more than weights_only=True (torch 2.0.1 has no allowlist API) are loaded through this
# restricted unpickler: only the globals listed here can be imported, anything else raises. The list is the
# static inventory of mica.tar (gcp: pickle_globals.py, 2026-11-06); torch storages are resolved by torch itself.
SAFE_GLOBALS = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
                ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
                ("_codecs", "encode")}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in SAFE_GLOBALS:
            raise pickle.UnpicklingError(f"global {module}.{name} is not in the checkpoint allowlist")
        return super().find_class(module, name)


restricted_pickle = types.SimpleNamespace(Unpickler=_RestrictedUnpickler, __name__="restricted_pickle",
                                          load=lambda f, **kw: _RestrictedUnpickler(f, **kw).load())


# 68-point indices (iBUG order) used to derive a 5-point set for ArcFace-style crops
EYE_L68, EYE_R68, NOSE68, MOUTH_L68, MOUTH_R68 = list(range(36, 42)), list(range(42, 48)), 30, 48, 54


def scans(bundle):
    return sorted(d for d in os.listdir(bundle) if os.path.isfile(os.path.join(bundle, d, "landmarks.npz")))


def load_scan(bundle, scan):
    z = np.load(os.path.join(bundle, scan, "landmarks.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def five_points(lm68):
    """Eye centres, nose tip, mouth corners in image order (left to right in the image), as insightface expects."""
    e1, e2 = lm68[EYE_L68].mean(0), lm68[EYE_R68].mean(0)
    m1, m2 = lm68[MOUTH_L68], lm68[MOUTH_R68]
    eyes = sorted([e1, e2], key=lambda p: p[0])
    mouth = sorted([m1, m2], key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], lm68[NOSE68], mouth[0], mouth[1]], np.float32)


def intrinsics(f_px, size):
    return np.array([[f_px, 0, size / 2.0], [0, f_px, size / 2.0], [0, 0, 1.0]])


def peak_mem_mb():
    try:
        import torch
        return float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else -1.0
    except Exception:  # noqa: BLE001 - provenance only
        return -1.0


def run_views(bundle, method, version, fn):
    """fn(png_path, lm68 or None, f_px, size) -> dict with V (and optionally V_cam_mm). Writes one npz per view."""
    summary = {}
    for scan in scans(bundle):
        meta = load_scan(bundle, scan)
        out = os.path.join(bundle, scan, f"pred_{method}")
        os.makedirs(out, exist_ok=True)
        counts = {"ok": 0, "no_face": 0, "error": 0}
        only = os.environ.get("VIEW_FILTER")  # regex on view names: run a priority subset first, the rest later
        for j, name in enumerate(meta["names"]):
            name = str(name)
            if only and not re.search(only, name):
                continue  # not written, so a later pass (RESUME=1, no filter) still runs it
            prev = os.path.join(out, name + ".npz")
            if os.environ.get("RESUME") == "1" and os.path.exists(prev):
                try:  # resume after a VM stop: keep finished views (any status), redo unreadable partial files
                    st = str(np.load(prev)["status"])
                    counts["ok" if st == "ok" else "no_face" if st == "no_face" else "error"] += 1
                    continue
                except Exception:  # noqa: BLE001 - truncated file from the stop: recompute it
                    pass
            lm = meta["lm68"][j] if str(meta["status"][j]) == "ok" else None
            t0 = time.time()
            try:
                res = fn(os.path.join(bundle, scan, "views", name + ".png"), lm, float(meta["f_px"][j]), int(meta["size"]))
                status = "ok" if res is not None else "no_face"
            except Exception as e:  # noqa: BLE001 - recorded per view, never silent
                res, status = None, f"error:{type(e).__name__}"
                traceback.print_exc()
            payload = {"status": status, "method": method, "method_version": version,
                       "runtime_s": time.time() - t0, "peak_gpu_mem_mb": peak_mem_mb()}
            if res:
                payload.update({k: np.asarray(v, np.float32) for k, v in res.items()})
            np.savez_compressed(os.path.join(out, name + ".npz"), **payload)
            counts["ok" if status == "ok" else "no_face" if status == "no_face" else "error"] += 1
        summary[scan] = counts
        print(json.dumps({"scan": scan, "method": method, **counts, "peak_gpu_mem_mb": peak_mem_mb()}), flush=True)
    return summary


def reprojection_report(bundle, method):
    """Sanity check right after a run: median distance (px) between the method's own 68 landmarks mapped to the
    original image and the bundle's 3DDFA_V2 landmarks. A few px is expected; tens of px means a coordinate
    convention bug (mirrored x, wrong crop scale) and the run must not be evaluated."""
    rows = {}
    for scan in scans(bundle):
        meta = load_scan(bundle, scan)
        errs = []
        for j, name in enumerate(meta["names"]):
            f = os.path.join(bundle, scan, f"pred_{method}", str(name) + ".npz")
            if not os.path.exists(f) or str(meta["status"][j]) != "ok":
                continue
            z = np.load(f)
            if str(z["status"]) == "ok" and "lmk68_px" in z.files:
                errs.append(float(np.median(np.linalg.norm(z["lmk68_px"] - meta["lm68"][j], axis=1))))
        rows[scan] = {"views": len(errs), "median_px": float(np.median(errs)) if errs else None,
                      "max_px": float(np.max(errs)) if errs else None}
    return rows


if __name__ == "__main__":
    import sys
    print(json.dumps(reprojection_report(sys.argv[1], sys.argv[2]), indent=1))
