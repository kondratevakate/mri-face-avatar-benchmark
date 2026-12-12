"""3DDFA_V2 (MobileNet, BFM no-neck) on every rendered view, plus the mean-face control: the same parameters with
the 40 shape and 10 expression coefficients set to zero, so it keeps the method's own pose and scale.

Usage (registration-env): python run_tddfa.py SCAN_DIR [SCAN_DIR ...]
Writes SCAN_DIR/tddfa/<view>.npz with V (n x 3, image px, y down, z toward the viewer, min z = 0), V_mean,
roi_box, det_score; SCAN_DIR/tddfa/bfm.npz with the triangles and the mean shape once.
Detector: FaceBoxes from the same checkout (pure-Python NMS fallback, as in faceage-to-brainage run_3ddfa_v2.py).
"""
import glob
import json
import os
import sys
import types

import numpy as np

REPO = os.environ.get("TDDFA_REPO", "TDDFA_REPO_NOT_SET")


def _python_nms():
    def nms(dets, thresh):
        if dets.shape[0] == 0:
            return []
        x1, y1, x2, y2, sc = (dets[:, i] for i in range(5))
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order, keep = sc.argsort()[::-1], []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
            h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
            ov = w * h / (areas[i] + areas[order[1:]] - w * h)
            order = order[np.where(ov <= thresh)[0] + 1]
        return keep
    mod = types.ModuleType("FaceBoxes.utils.nms_wrapper")
    mod.nms = nms
    sys.modules["FaceBoxes.utils.nms_wrapper"] = mod


def load(config="mb1_120x120.yml"):
    import yaml
    if not hasattr(np, "long"):
        np.long = np.int64
    sys.path.insert(0, REPO)
    cwd = os.getcwd()
    os.chdir(REPO)  # upstream resolves some asset paths relative to the checkout
    try:
        _python_nms()
        from FaceBoxes import FaceBoxes
        from TDDFA import TDDFA
        cfg = yaml.safe_load(open(os.path.join(REPO, "configs", config)))
        cfg["checkpoint_fp"] = os.path.join(REPO, cfg["checkpoint_fp"])
        cfg["bfm_fp"] = os.path.join(REPO, cfg["bfm_fp"])
        return FaceBoxes(), TDDFA(gpu_mode=False, **cfg)
    finally:
        os.chdir(cwd)


MIN_MASK_PX = 2000  # CelebA v2 exclusion rule "small_mask" (donor_ladder_face.prep)


def frame_to_image(V, A):
    """Vertices in the prepped frame (px) -> original render px: inverse 2D map for x, y; depth divided by the
    isotropic scale sqrt|det| (exact for the similarity variant, an approximation for the v2 affine)."""
    M = np.vstack([A, [0, 0, 1.0]])
    Mi = np.linalg.inv(M)
    xy = np.c_[V[:, :2], np.ones(len(V))] @ Mi[:2].T
    return np.c_[xy, V[:, 2] / np.sqrt(abs(np.linalg.det(A[:, :2])))]


def main():
    """python run_tddfa.py [--variant raw|mb05|v2|sim] SCAN_DIR [...]. raw / mb05: FaceBoxes on the render with
    the MobileNet x1.0 / x0.5 backbone. v2/sim: the CelebA
    preprocessed image from prep_renders.py, box = MediaPipe landmark extent (the detector of that pipeline),
    output mapped back to render pixels."""
    import cv2
    args = sys.argv[1:]
    variant = "raw"
    if args and args[0] == "--variant":
        variant, args = args[1], args[2:]
    fb, tddfa = load("mb05_120x120.yml" if variant == "mb05" else "mb1_120x120.yml")
    for scan in args:
        out = os.path.join(scan, "tddfa" if variant == "raw" else f"tddfa_{variant}")
        src = os.path.join(scan, "views" if variant in ("raw", "mb05") else f"prep_{variant}")
        os.makedirs(out, exist_ok=True)
        np.savez_compressed(os.path.join(out, "bfm.npz"), tri=np.asarray(tddfa.tri, np.int32),
                            u=np.asarray(tddfa.bfm.u, np.float32).reshape(-1, 3))
        counts = {"ok": 0, "no_face": 0, "small_mask": 0}
        for view in sorted(glob.glob(os.path.join(scan, "views", "*.png"))):
            name = os.path.splitext(os.path.basename(view))[0]
            A = None
            if variant in ("raw", "mb05"):
                img = cv2.imread(view)
                boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1]
            else:
                meta = np.load(os.path.join(src, name + ".npz"))
                if str(meta["status"]) != "ok":
                    boxes = []
                elif meta["mask_frac"] * 128 * 128 < MIN_MASK_PX:
                    counts["small_mask"] += 1
                    np.savez_compressed(os.path.join(out, name + ".npz"), status="small_mask")
                    continue
                else:
                    img = cv2.imread(os.path.join(src, name + ".png"))
                    L, A = meta["L_frame"], meta["A"]
                    boxes = [[L[:, 0].min(), L[:, 1].min(), L[:, 0].max(), L[:, 1].max(), 1.0]]
            if not boxes:
                counts["no_face"] += 1
                np.savez_compressed(os.path.join(out, name + ".npz"), status="no_face")
                continue
            params, rois = tddfa(img, boxes)
            p = params[0]
            pm = p.copy()
            pm[12:] = 0.0  # mean BFM shape, neutral expression, same pose and scale
            V = tddfa.recon_vers([p], rois, dense_flag=True)[0].T
            Vm = tddfa.recon_vers([pm], rois, dense_flag=True)[0].T
            if A is not None:
                V, Vm = frame_to_image(V, A), frame_to_image(Vm, A)
            np.savez_compressed(os.path.join(out, name + ".npz"), status="ok", V=V.astype(np.float32),
                                V_mean=Vm.astype(np.float32), roi_box=np.asarray(rois[0], np.float32),
                                det_score=float(boxes[0][4]), param=p.astype(np.float32))
            counts["ok"] += 1
        print(json.dumps({"scan": os.path.basename(scan), **counts}))


if __name__ == "__main__":
    main()
