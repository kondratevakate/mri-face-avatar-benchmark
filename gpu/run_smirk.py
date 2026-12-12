"""SMIRK on every view (env: smirk; repo: $SMIRK_REPO with assets/FLAME2020/generic_model.pkl; checkpoint
$SMIRK_CKPT, e.g. pretrained_models/SMIRK_em1.pt).

Crop exactly as SMIRK's demo (--crop): MediaPipe landmark extent, scale 1.4, similarity to 224 px. The MediaPipe
landmarks come from the bundle (same detector SMIRK uses, run once locally), so no detector runs here.
Projection is DECA's weak perspective (src/renderer/util.py batch_orth_proj, then y and z negated in
Renderer.forward), so the mapping to original pixels and the depth sign are those of run_deca.crop_to_image.
Usage: python run_smirk.py BUNDLE
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import run_views  # noqa: E402
from run_deca import crop_to_image  # noqa: E402  (pure numpy; does not import DECA)

RES = 224


def crop_tform(mp):
    from skimage.transform import estimate_transform
    left, right, top, bottom = mp[:, 0].min(), mp[:, 0].max(), mp[:, 1].min(), mp[:, 1].max()
    old = (right - left + bottom - top) / 2
    c = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old * 1.4)
    src = np.array([[c[0] - size / 2, c[1] - size / 2], [c[0] - size / 2, c[1] + size / 2], [c[0] + size / 2, c[1] - size / 2]])
    return estimate_transform("similarity", src, np.array([[0, 0], [0, RES - 1], [RES - 1, 0]]))


def main():
    import cv2
    import torch
    from skimage.transform import warp
    REPO, CKPT = os.environ["SMIRK_REPO"], os.environ["SMIRK_CKPT"]
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    from src.FLAME.FLAME import FLAME
    from src.renderer.util import batch_orth_proj
    from src.smirk_encoder import SmirkEncoder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SmirkEncoder().to(dev)
    ck = torch.load(CKPT, map_location=dev, weights_only=True)
    enc.load_state_dict({k.replace("smirk_encoder.", ""): v for k, v in ck.items() if "smirk_encoder" in k})
    enc.eval()
    flame = FLAME().to(dev)
    from common import load_scan, scans
    mp_by_png = {}
    for scan in scans(sys.argv[1]):
        m = load_scan(sys.argv[1], scan)
        for j, n in enumerate(m["names"]):
            mp_by_png[os.path.join(sys.argv[1], scan, "views", str(n) + ".png")] = m["mp478"][j]

    def fn(png, lm68, f_px, size):
        mp = mp_by_png[png]
        if not np.isfinite(mp).all():
            return None
        img = cv2.imread(png)
        tf = crop_tform(mp)
        crop = warp(img, tf.inverse, output_shape=(RES, RES), preserve_range=True).astype(np.uint8)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = torch.tensor(crop).permute(2, 0, 1)[None].float().to(dev) / 255.0
        with torch.no_grad():
            out = enc(x)
            fo = flame.forward(out)
            tv = batch_orth_proj(fo["vertices"], out["cam"])
            lk = batch_orth_proj(fo["landmarks_fan"], out["cam"])
            # mean-face control: FLAME's own zero_shape switch, same expression, pose and camera
            tm = batch_orth_proj(flame.forward(out, zero_shape=True)["vertices"], out["cam"])
        tv[:, :, 1:] = -tv[:, :, 1:]
        tm[:, :, 1:] = -tm[:, :, 1:]
        lk[:, :, 1:] = -lk[:, :, 1:]
        lk = lk[0].cpu().numpy()
        return {"V": crop_to_image(tv[0].cpu().numpy(), tf.params),
                "lmk68_px": crop_to_image(np.c_[lk[:, :2], np.zeros(len(lk))], tf.params)[:, :2],
                "V_mean": crop_to_image(tm[0].cpu().numpy(), tf.params)}

    run_views(sys.argv[1], "smirk", "SMIRK (" + os.path.basename(CKPT) + ")", fn)


if __name__ == "__main__":
    main()
