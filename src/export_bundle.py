"""Make the GPU bundle: renders plus landmarks only (no MRI mesh, no camera pose, no ground truth).

Usage (registration-env): python export_bundle.py BUNDLE_DIR SCAN_DIR [SCAN_DIR ...]
Per scan writes BUNDLE_DIR/<scan>/views/*.png and landmarks.npz (see gpu/common.py). 68 landmarks come from the
3DDFA_V2 run already in SCAN_DIR/tddfa (sparse reconstruction of the same parameters), MediaPipe 478 from
SCAN_DIR/mediapipe/_landmarks3d.npz. The renders show an MRI-derived face: the bundle is private data and may go
only to storage the PI controls; the data terms of each source decide whether it may leave this machine at all.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def main():
    import run_tddfa
    out, scans = sys.argv[1], sys.argv[2:]
    _, tddfa = run_tddfa.load("mb1_120x120.yml")
    for scan in scans:
        meta = json.load(open(os.path.join(scan, "meta.json")))
        names = [v["name"] for v in meta["views"]]
        dst = os.path.join(out, os.path.basename(scan.rstrip("/\\")))
        os.makedirs(os.path.join(dst, "views"), exist_ok=True)
        mp = np.load(os.path.join(scan, "mediapipe", "_landmarks3d.npz"))
        n = len(names)
        lm68 = np.full((n, 68, 2), np.nan, np.float32)
        status, f_px = [], np.zeros(n, np.float32)
        for j, name in enumerate(names):
            shutil.copy2(os.path.join(scan, "views", name + ".png"), os.path.join(dst, "views", name + ".png"))
            f_px[j] = float(np.load(os.path.join(scan, "views", name + ".npz"))["f"])
            p = np.load(os.path.join(scan, "tddfa", name + ".npz"))
            if str(p["status"]) != "ok":
                status.append("no_face")
                continue
            lm = tddfa.recon_vers([p["param"]], [p["roi_box"]], dense_flag=False)[0]
            lm68[j] = lm[:2].T
            status.append("ok")
        mp478 = mp["L"].astype(np.float32)  # same order as sorted views (run_mediapipe sorts the PNG list)
        mp_names = sorted(names)
        assert mp478.shape[0] == n, "MediaPipe landmark count does not match views"
        order = [mp_names.index(x) for x in names]
        np.savez_compressed(os.path.join(dst, "landmarks.npz"), names=np.array(names), lm68=lm68,
                            status=np.array(status), mp478=mp478[order], f_px=f_px, size=int(meta["size"]))
        print(json.dumps({"scan": os.path.basename(dst), "views": n, "lm68_ok": status.count("ok"),
                          "mp_ok": int(np.isfinite(mp478[:, 0, 0]).sum())}))


if __name__ == "__main__":
    main()
