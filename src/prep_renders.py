"""CelebA v2 preprocessing (identity-ladder-metric/src/donor_ladder_face.py, stage `prep`, Amendment 2) applied to
the MRI renders, so the avatar methods see the same input domain as the photo pipeline.

Variants
- v2      exact v2: least-squares AFFINE of all 478 MediaPipe landmarks onto the saved v2 template (128 px frame),
          grey level, MediaPipe selfie-multiclass face-skin mask inside the warped landmark hull,
          illumination_correct (sigma 16), z-score inside the mask.
- sim     same mask, illumination and z-score, but a SIMILARITY on irises + mouth centre onto the v1 canonical
          points (no shear / anisotropic scale, so the face's 2D proportions are kept).
Image written for the avatar methods: 128 + 42 * z inside the mask, 0 outside (uint8, grey replicated to RGB).
Usage (identity-ladder-metric/.venv-face): python prep_renders.py SCAN_DIR
Writes SCAN_DIR/prep_<variant>/<view>.png and .npz (A: 2 x 3 original px -> frame px, L_frame, mask_frac, status).
"""
import glob
import json
import os
import sys

import numpy as np

ILM = os.environ.get("ILM_SRC", "ILM_SRC_NOT_SET")
sys.path.insert(0, ILM)
import donor_ladder_face as dl  # noqa: E402  (pure functions and constants only)

TEMPLATE = os.path.join(dl.DATA, "projects", "identity-ladder-metric", "face-ladder-20261105-v1", "frame_v2.npz")
GAIN = 42.0


def to_uint8(x, m):
    return np.where(m, np.clip(128 + GAIN * x, 1, 255), 0).astype(np.uint8)


def prep_one(rgb, L, tmpl, oval, seg, variant):
    import cv2
    import mediapipe as mp
    cat = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).category_mask.numpy_view().copy()
    hull = np.zeros(cat.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(L[oval].astype(np.int32))], 1)
    if variant == "v2":
        A = dl.affine_fit(L, tmpl)
    else:
        eyes = sorted([L[dl.IRIS_A], L[dl.IRIS_B]], key=lambda p: p[0])
        A = dl.similarity(np.array([eyes[0], eyes[1], 0.5 * (L[dl.LIP_UP] + L[dl.LIP_LO])]),
                          np.array([dl.EYE_L, dl.EYE_R, dl.MOUTH]))
    S = dl.SIZE
    y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    g = cv2.warpAffine(y, A, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
    cw = cv2.warpAffine(cat, A, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
    hw = cv2.warpAffine(hull, A, (S, S), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    inb = cv2.warpAffine(np.ones_like(y), A, (S, S), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    m = (cw == dl.FACE_SKIN) & hw & inb
    g = dl.illumination_correct(g, m)
    v = g[m]
    x = np.where(m, (g - v.mean()) / max(v.std(), 1e-6), 0) if v.size > 50 else np.zeros_like(g)
    return to_uint8(x, m), A, m


def main():
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image
    sys.path.insert(0, os.path.dirname(__file__))
    import mp_landmarks

    scan = sys.argv[1]
    tmpl = np.load(TEMPLATE)["template_shape"].astype(float)
    oval = sorted({c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL})
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=dl.SEGMENTER), running_mode=vision.RunningMode.IMAGE,
        output_category_mask=True))
    pngs = sorted(glob.glob(os.path.join(scan, "views", "*.png")))
    lmz = os.path.join(scan, "views_landmarks.npz")
    if not os.path.exists(lmz):
        json.dump(pngs, open(lmz + ".in.json", "w"))
        sys.argv = ["mp_landmarks", lmz + ".in.json", lmz]
        mp_landmarks.main()
    z = np.load(lmz)
    counts = {}
    for variant in ("v2", "sim"):
        out = os.path.join(scan, f"prep_{variant}")
        os.makedirs(out, exist_ok=True)
        for j, png in enumerate(pngs):
            name = os.path.splitext(os.path.basename(png))[0]
            if str(z["status"][j]) != "ok":
                np.savez_compressed(os.path.join(out, name + ".npz"), status="no_landmarks")
                counts[f"{variant}_no_landmarks"] = counts.get(f"{variant}_no_landmarks", 0) + 1
                continue
            rgb = np.ascontiguousarray(np.asarray(Image.open(png).convert("RGB")))
            L = z["L"][j].astype(float)
            img, A, m = prep_one(rgb, L, tmpl, oval, seg, variant)
            Image.fromarray(np.repeat(img[..., None], 3, 2)).save(os.path.join(out, name + ".png"))
            np.savez_compressed(os.path.join(out, name + ".npz"), status="ok", A=A, L_frame=dl.apply(A, L),
                                mask_frac=float(m.mean()))
            counts[f"{variant}_ok"] = counts.get(f"{variant}_ok", 0) + 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
