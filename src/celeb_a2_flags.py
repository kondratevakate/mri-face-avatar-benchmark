"""Amendment A2: automatic glasses and headwear scores for the identity photos, with QC sheets for the PI.

MediaPipe selfie multiclass segmenter (classes: 0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes,
5 others = accessories). Per photo, inside boxes built from the MediaPipe face landmarks:
- glasses score:  fraction of class "others" in the eye band (outer eye corners 33..263 widened by 15 %, from the
  brow line to below the lower lids);
- headwear score: fraction of "hair" or "others" in the forehead band (same width, from the top of the face mesh,
  landmark 10, to the brow line).
No photo is excluded and no threshold is applied here: the PI sets the thresholds on the QC sheets, which show
photos at evenly spaced ranks of each score (never chosen by quality), sorted by the score.

Usage (Python env with mediapipe): python -I src/celeb_a2_flags.py --p0 CPU_DIR
Writes CPU_DIR/a2/flags_PRIVATE.npz, a2_glasses_PRIVATE.png, a2_headwear_PRIVATE.png (the PI only) and
a2_scores_facefree.png (histograms).
"""
import argparse
import json
import os

import numpy as np

SEG = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET") + r"\projects\identity-ladder-metric\models\mediapipe-selfie-multiclass" \
      r"\selfie_multiclass_256x256.tflite"
BROW, LID, EYES, TOP = (70, 105, 334, 300), (145, 374), (33, 263), 10
N_SHEET = 48


def bands(L):
    """Eye band and forehead band as (x0, x1, y0, y1) in pixels."""
    x0, x1 = L[EYES[0], 0], L[EYES[1], 0]
    w = x1 - x0
    x0, x1 = x0 - .15 * w, x1 + .15 * w
    brow = L[list(BROW), 1].min()
    lid = L[list(LID), 1].max()
    return (x0, x1, brow, lid + .25 * (lid - brow)), (x0, x1, L[TOP, 1], brow)


def frac(mask, box, classes):
    h, w = mask.shape
    x0, x1, y0, y1 = (int(round(v)) for v in box)
    x0, x1, y0, y1 = max(x0, 0), min(x1, w), max(y0, 0), min(y1, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.nan
    return float(np.isin(mask[y0:y1, x0:x1], classes).mean())


def sheet(jobs, idx, score, boxes, title, path):
    import cv2
    T, tiles = 180, []
    order = idx[np.argsort(score[idx])]
    pick = order[np.round(np.linspace(0, len(order) - 1, N_SHEET)).astype(int)]
    for j in pick:
        img = cv2.imread(jobs[j]["path"])
        x0, x1, y0, y1 = (int(v) for v in boxes[j])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 1)
        s = T / max(img.shape[:2])
        im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        c = np.full((T + 22, T, 3), 255, np.uint8)
        c[22:22 + im.shape[0], :im.shape[1]] = im
        cv2.putText(c, f"{score[j]:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        tiles.append(c)
    grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    head = np.full((36, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(path, np.vstack([head, grid]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    a = ap.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    out = os.path.join(a.cpu, "a2")
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    lm = np.load(os.path.join(a.cpu, "mediapipe_PRIVATE.npz"))
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=SEG), output_category_mask=True))
    n = len(jobs)
    gl, hw = np.full(n, np.nan), np.full(n, np.nan)
    eb, fb = np.zeros((n, 4)), np.zeros((n, 4))
    idx = np.array([j["j"] for j in jobs if j["group"] == "id"])
    for c, j in enumerate(idx):
        if lm["status"][j] != "ok":
            continue
        img = cv2.imread(jobs[j]["path"])
        r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        mask = np.squeeze(r.category_mask.numpy_view())  # (H, W) or (H, W, 1) depending on the build
        if mask.shape != img.shape[:2]:
            raise ValueError(f"segmenter mask {mask.shape} does not match the image {img.shape[:2]}")
        eb[j], fb[j] = bands(lm["L"][j])
        gl[j], hw[j] = frac(mask, eb[j], [5]), frac(mask, fb[j], [1, 5])
        if (c + 1) % 250 == 0:
            print(json.dumps({"done": c + 1, "of": len(idx)}), flush=True)
    np.savez_compressed(os.path.join(out, "flags_PRIVATE.npz"), j=np.arange(n), glasses_score=gl, headwear_score=hw)
    good = idx[np.isfinite(gl[idx]) & np.isfinite(hw[idx])]
    sheet(jobs, good, gl, eb, "A2 glasses score (share of 'accessories' in the yellow eye band), sorted: "
          "from which score are glasses real?", os.path.join(out, "a2_glasses_PRIVATE.png"))
    sheet(jobs, good, hw, fb, "A2 headwear score (share of hair or accessories in the yellow forehead band), "
          "sorted: from which score is the forehead covered?", os.path.join(out, "a2_headwear_PRIVATE.png"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, (s, t) in enumerate([(gl[good], "glasses score"), (hw[good], "headwear score")]):
        ax[k].hist(s, bins=40)
        ax[k].set_yscale("log")
        ax[k].set_xlabel(t)
        ax[k].set_ylabel("photos")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "a2_scores_facefree.png"), dpi=100)

    def q(s):
        return {f"p{p}": round(float(np.percentile(s, p)), 3) for p in (50, 75, 90, 95, 99)}
    print(json.dumps({"n": int(len(good)), "glasses": q(gl[good]), "headwear": q(hw[good]),
                      "glasses_gt_0.1": int((gl[good] > .1).sum()), "headwear_gt_0.5": int((hw[good] > .5).sum())}))


if __name__ == "__main__":
    main()
