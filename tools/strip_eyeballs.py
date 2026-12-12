"""Sensitivity variant for FLAME methods: the same prediction without the eyeball vertices.

Usage: python tools/strip_eyeballs.py FLAME_MASKS_PKL OUT_ROOT METHOD [METHOD ...]
FLAME's mesh includes both eyeballs; under closed lids (MRI) they sit behind the skin and their nearest MRI vertex
is periorbital, so they inflate the periorbital and whole-face error. For every scan dir in OUT_ROOT with
pred_<method>, writes pred_<method>_noeye: V (and V_cam_mm if present) without the vertices of the masks
'left_eyeball' and 'right_eyeball' from FLAME_masks.pkl (read with the restricted unpickler). Other keys and failed
views are copied unchanged. Evaluate it as ext:<method>_noeye.
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))
from common import restricted_pickle  # noqa: E402

FLAME_N = 5023


def eyeball_index(masks_pkl):
    with open(masks_pkl, "rb") as f:
        m = restricted_pickle.load(f, encoding="latin1")
    idx = np.union1d(np.asarray(m["left_eyeball"]), np.asarray(m["right_eyeball"])).astype(int)
    if not len(idx) or idx.max() >= FLAME_N:
        raise SystemExit(f"unexpected eyeball indices in {masks_pkl}")
    return idx


def strip(out_root, method, eye):
    keep = np.setdiff1d(np.arange(FLAME_N), eye)
    done = 0
    for scan in sorted(os.listdir(out_root)):
        src = os.path.join(out_root, scan, f"pred_{method}")
        if not os.path.isdir(src):
            continue
        dst = src + "_noeye"
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for f in sorted(os.listdir(src)):
            if not f.endswith(".npz"):
                continue
            z = dict(np.load(os.path.join(src, f)))
            if str(z["status"]) == "ok":
                if len(z["V"]) != FLAME_N:
                    raise SystemExit(f"{scan}/{f}: {len(z['V'])} vertices, not FLAME's {FLAME_N}")
                for k in ("V", "V_cam_mm"):
                    if k in z:
                        z[k] = z[k][keep]
            np.savez_compressed(os.path.join(dst, f), **z)
        done += 1
    return done


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    eye = eyeball_index(sys.argv[1])
    for m in sys.argv[3:]:
        print(m, "scans", strip(sys.argv[2], m, eye), "eyeball vertices removed", len(eye), flush=True)


if __name__ == "__main__":
    main()
