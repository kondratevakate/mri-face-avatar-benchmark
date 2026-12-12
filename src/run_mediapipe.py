"""MediaPipe Face Landmarker (478-point mesh) as a reconstruction baseline: the landmark mesh with its relative
depth is treated like any other image-space prediction (px, y down, z toward the viewer).

Usage (identity-ladder-metric/.venv-face): python run_mediapipe.py SCAN_DIR [SCAN_DIR ...]
Writes SCAN_DIR/mediapipe/<view>.npz with status and V (478 x 3).
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mp_landmarks  # noqa: E402


def main():
    for scan in sys.argv[1:]:
        pngs = sorted(glob.glob(os.path.join(scan, "views", "*.png")))
        out = os.path.join(scan, "mediapipe")
        os.makedirs(out, exist_ok=True)
        lmz = os.path.join(out, "_landmarks3d.npz")
        json.dump(pngs, open(lmz + ".in.json", "w"))
        argv, sys.argv = sys.argv, ["mp_landmarks", lmz + ".in.json", lmz]
        try:
            mp_landmarks.main()
        finally:
            sys.argv = argv
        z = np.load(lmz)
        n_ok = 0
        for j, png in enumerate(pngs):
            name = os.path.splitext(os.path.basename(png))[0]
            if str(z["status"][j]) != "ok":
                np.savez_compressed(os.path.join(out, name + ".npz"), status="no_face")
                continue
            V = np.c_[z["L"][j], z["Z"][j]].astype(np.float32)
            np.savez_compressed(os.path.join(out, name + ".npz"), status="ok", V=V)
            n_ok += 1
        print(json.dumps({"scan": os.path.basename(scan), "ok": n_ok, "views": len(pngs)}))


if __name__ == "__main__":
    main()
