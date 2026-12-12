"""MICA on every view (env: mica; repo: $MICA_REPO with data/pretrained/mica.tar and data/FLAME2020/generic_model.pkl).

MICA predicts a neutral METRIC FLAME shape and no camera. To place it we solve PnP with the TRUE intrinsics of the
render (f_px, principal point at the image centre) between MICA's own 3D landmarks (inner 51 points, 17-67; the jaw
contour is view-dependent) and the bundle's 68 landmarks. This gives:
  V_cam_mm  MICA mesh in OpenCV camera mm  -> level A (metric claim: size and distance from MICA + PnP)
  V         its projection in pixels with depth in px -> levels B and C like every other method.
The 5-point ArcFace crop uses the same landmarks (insightface RetinaFace is not used, for comparability).
Usage: python run_mica.py BUNDLE
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import five_points, intrinsics, restricted_pickle, run_views  # noqa: E402

INNER = list(range(17, 68))


def place(mesh_mm, lmk3d_mm, lm68, K):
    """PnP of FLAME canonical landmarks (mm) onto 2D landmarks; returns camera-space mesh (mm) and pixel vertices."""
    import cv2
    ok, rvec, tvec = cv2.solvePnP(lmk3d_mm[INNER].astype(np.float64), lm68[INNER].astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("PnP failed")
    Rm, _ = cv2.Rodrigues(rvec)
    Pc = mesh_mm @ Rm.T + tvec.ravel()
    if np.median(Pc[:, 2]) <= 0:
        raise RuntimeError("PnP put the face behind the camera")
    uv = Pc[:, :2] / Pc[:, 2:3] * K[0, 0] + K[:2, 2]
    z_px = -(Pc[:, 2] - np.median(Pc[:, 2])) * K[0, 0] / np.median(Pc[:, 2])  # toward viewer, px at face depth
    return Pc, np.c_[uv, z_px]


def main():
    import cv2
    import torch
    REPO = os.environ["MICA_REPO"]
    sys.path.insert(0, REPO)
    os.chdir(REPO)  # MICA resolves data/ relative to the checkout
    from insightface.app.common import Face
    from insightface.utils import face_align
    from configs.config import get_cfg_defaults
    from datasets.creation.util import get_arcface_input
    from utils import util
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_cfg_defaults()
    cfg.model.testing = True
    mica = util.find_model_using_name(model_dir="micalib.models", model_name=cfg.model.name)(cfg, dev)
    ck = torch.load(os.path.join(REPO, "data", "pretrained", "mica.tar"), map_location=dev,
                    pickle_module=restricted_pickle)  # holds numpy objects: allowlisted unpickler, see common.py
    mica.arcface.load_state_dict(ck["arcface"])
    mica.flameModel.load_state_dict(ck["flameModel"])
    mica.eval()

    def fn(png, lm68, f_px, size):
        if lm68 is None:
            return None
        img = cv2.imread(png)
        kps = five_points(lm68)
        face = Face(bbox=np.r_[lm68.min(0), lm68.max(0)], kps=kps, det_score=1.0)
        blob, _ = get_arcface_input(face, img)
        aimg = face_align.norm_crop(img, landmark=kps, image_size=224)[:, :, ::-1] / 255.0
        image = torch.tensor(aimg.transpose(2, 0, 1).copy(), dtype=torch.float32, device=dev)[None]
        arc = torch.tensor(blob, dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            op = mica.decode(mica.encode(image, arc))
            mesh = op["pred_canonical_shape_vertices"]
            lmk = mica.flame.compute_landmarks(mesh)
            # mean-face control: zero FLAME shape code, placed by the same PnP on its own landmarks
            mmean, _, _ = mica.flame(shape_params=torch.zeros_like(op["pred_shape_code"]))
            lmean = mica.flame.compute_landmarks(mmean)
        K = intrinsics(f_px, size)
        L3 = lmk[0].cpu().numpy() * 1000.0
        Pc, V = place(mesh[0].cpu().numpy() * 1000.0, L3, lm68, K)
        _, Lpx = place(L3, L3, lm68, K)  # MICA's own landmarks through the same pose, for the reprojection check
        _, Vm = place(mmean[0].cpu().numpy() * 1000.0, lmean[0].cpu().numpy() * 1000.0, lm68, K)
        return {"V": V, "V_cam_mm": Pc, "lmk68_px": Lpx[:, :2], "V_mean": Vm}

    run_views(sys.argv[1], "mica", "MICA (mica.tar)", fn)


if __name__ == "__main__":
    main()
