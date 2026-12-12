"""MediaPipe FaceLandmarker on the celebrity photo-arm job list (CPU): landmarks, blendshapes and head pose.

MediaPipe is the 2D/landmark baseline of tests 1 and 2 and the method-independent source of the expression and
pose covariates (protocol P0, amendment A1). Largest face is taken; the image is not required to have one face
here, because eligibility was already applied in S0.

Usage (Python env with mediapipe): python -I src/celeb_cpu_mediapipe.py --p0 OUT_DIR
Reads OUT_DIR/jobs_PRIVATE.json; writes OUT_DIR/mediapipe_PRIVATE.npz.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from celeb_s0_select import MODEL, pose_from_matrix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("out")
    a = ap.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    jobs = json.load(open(os.path.join(a.out, "jobs_PRIVATE.json")))
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=2,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True))
    n = len(jobs)
    L = np.full((n, 478, 3), np.nan, np.float32)  # x, y in pixels; z in pixels of image width (MediaPipe scale)
    bs = np.full((n, 52), np.nan, np.float32)
    pose = np.full((n, 3), np.nan, np.float32)
    hw = np.zeros((n, 2), np.int32)
    status = np.array(["unreadable"] * n, dtype="<U10")
    names, t0 = None, time.time()
    for i, job in enumerate(jobs):
        img = cv2.imread(job["path"])
        if img is None:
            continue
        hw[i] = img.shape[:2]
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks:
            status[i] = "no_face"
            continue
        k = int(np.argmax([max(p.y for p in f) - min(p.y for p in f) for f in r.face_landmarks]))
        w, h = img.shape[1], img.shape[0]
        L[i] = [(p.x * w, p.y * h, p.z * w) for p in r.face_landmarks[k]]
        bs[i] = [c.score for c in r.face_blendshapes[k]]
        names = names or [c.category_name for c in r.face_blendshapes[k]]
        pose[i] = pose_from_matrix(r.facial_transformation_matrixes[k])
        status[i] = "ok"
        if (i + 1) % 500 == 0 or i + 1 == n:
            el = time.time() - t0
            print(json.dumps({"done": i + 1, "of": n, "eta_min": round(el / (i + 1) * (n - i - 1) / 60, 1)}),
                  flush=True)
    np.savez_compressed(os.path.join(a.out, "mediapipe_PRIVATE.npz"), j=np.arange(n), status=status, L=L,
                        blendshapes=bs, pose=pose, hw=hw, blendshape_names=np.array(names))
    u, c = np.unique(status, return_counts=True)
    print(json.dumps(dict(zip(u.tolist(), c.tolist()))))


if __name__ == "__main__":
    main()
