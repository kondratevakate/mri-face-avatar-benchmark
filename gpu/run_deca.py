"""DECA on every view of a bundle (env: deca; repo: $DECA_REPO, FLAME2020 generic_model.pkl in $DECA_REPO/data).

Crop exactly as DECA's TestData with landmark input ('kpt68' box x1.1, crop x1.25, similarity to 224 px), using the
68 landmarks from the bundle (3DDFA_V2 on the same render) so that every method gets the same face box. Views
without landmarks are reported as no_face (DECA's own FAN detector is not used, for comparability).
Output (pred_contract): V in original render pixels, z toward the viewer in the same pixel units.
Note: DECA flips BOTH y and z after the orthographic projection (trans_verts[:, :, 1:] *= -1), so the
toward-viewer depth is -trans_verts_z.
Usage: python run_deca.py BUNDLE
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import run_views  # noqa: E402

RES = 224
SCALE = 1.25


def crop_tform(lm68):
    from skimage.transform import estimate_transform
    left, right = lm68[:, 0].min(), lm68[:, 0].max()
    top, bottom = lm68[:, 1].min(), lm68[:, 1].max()
    old = (right - left + bottom - top) / 2 * 1.1
    c = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old * SCALE)
    src = np.array([[c[0] - size / 2, c[1] - size / 2], [c[0] - size / 2, c[1] + size / 2], [c[0] + size / 2, c[1] - size / 2]])
    dst = np.array([[0, 0], [0, RES - 1], [RES - 1, 0]])
    return estimate_transform("similarity", src, dst)


def crop_to_image(trans_verts, tform_params):
    """DECA trans_verts (normalised crop units, y down, z away from the viewer) -> original pixels, z toward viewer."""
    uv = (trans_verts[:, :2] * 0.5 + 0.5) * RES
    Minv = np.linalg.inv(tform_params)
    xy = np.c_[uv, np.ones(len(uv))] @ Minv[:2].T
    s = np.sqrt(abs(np.linalg.det(Minv[:2, :2])))  # original px per crop px
    z = -trans_verts[:, 2] * (RES / 2.0) * s
    return np.c_[xy, z]


def mean_code(code, torch):
    """Copy of a DECA code dict with the identity (shape) code set to zero; everything else shared."""
    if "shape" not in code:
        raise KeyError("DECA code has no 'shape' entry")
    out = dict(code)
    out["shape"] = torch.zeros_like(code["shape"])
    return out


def main():
    import torch
    from skimage.io import imread
    from skimage.transform import warp
    REPO = os.environ["DECA_REPO"]
    sys.path.insert(0, REPO)
    from decalib.deca import DECA
    from decalib.utils.config import cfg
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.model.use_tex = False
    cfg.rasterizer_type = "pytorch3d"
    deca = DECA(config=cfg, device=dev)

    def fn(png, lm68, f_px, size):
        if lm68 is None:
            return None
        img = imread(png)[:, :, :3] / 255.0
        tf = crop_tform(lm68)
        crop = warp(img, tf.inverse, output_shape=(RES, RES)).transpose(2, 0, 1)
        with torch.no_grad():
            code = deca.encode(torch.tensor(crop, dtype=torch.float32, device=dev)[None])
            op = deca.decode(code, rendering=False, vis_lmk=False, return_vis=False, use_detail=False)
            # mean-face control: zero shape code, same expression, pose and camera (as GAGAvatar's V_mean)
            om = deca.decode(mean_code(code, torch), rendering=False, vis_lmk=False, return_vis=False,
                             use_detail=False)
        tv = op["trans_verts"][0].cpu().numpy()
        lmk = op["landmarks2d"][0].cpu().numpy()  # same normalised crop space as trans_verts (68 points)
        lmk_px = crop_to_image(np.c_[lmk, np.zeros(len(lmk))], tf.params)[:, :2]
        return {"V": crop_to_image(tv, tf.params), "lmk68_px": lmk_px,
                "V_mean": crop_to_image(om["trans_verts"][0].cpu().numpy(), tf.params)}

    run_views(sys.argv[1], "deca", "DECA-v2 (deca_model.tar)", fn)


if __name__ == "__main__":
    main()
