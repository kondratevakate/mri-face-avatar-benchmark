"""MediaPipe face landmarks for a list of images (runs in identity-ladder-metric/.venv-face).

Usage: python mp_landmarks.py IN_JSON OUT_NPZ
IN_JSON: list of image paths. OUT_NPZ: L (n x 478 x 2 px, NaN if failed), Z (n x 478, px, toward the viewer; MediaPipe's relative depth scaled
by the image width as its docs specify for x), status (str), pose (yaw, pitch, roll deg).
Same model file and options as the CelebA v2 pipeline (identity-ladder-metric/src/donor_ladder_face.py).
"""
import json
import math
import os
import sys

import numpy as np

DATA = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")
MODEL = os.path.join(DATA, "projects", "identity-ladder-metric", "models", "mediapipe-face-landmarker-v2",
                     "face_landmarker.task")


def pose_from_matrix(T):
    R = np.asarray(T)[:3, :3]
    yaw = math.degrees(math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])))
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def main():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image

    paths = json.load(open(sys.argv[1], encoding="utf-8"))
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=2,
        output_facial_transformation_matrixes=True))
    L = np.full((len(paths), 478, 2), np.nan, np.float32)
    Z = np.full((len(paths), 478), np.nan, np.float32)
    P = np.full((len(paths), 3), np.nan, np.float32)
    status = []
    for j, p in enumerate(paths):
        try:
            a = np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB")))
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a))
        except Exception as e:  # noqa: BLE001 - recorded per image
            status.append("error:" + type(e).__name__)
            continue
        if len(r.face_landmarks) != 1:
            status.append(f"faces:{len(r.face_landmarks)}")
            continue
        h, w = a.shape[:2]
        L[j] = [[q.x * w, q.y * h] for q in r.face_landmarks[0]]
        Z[j] = [-q.z * w for q in r.face_landmarks[0]]
        P[j] = pose_from_matrix(r.facial_transformation_matrixes[0])
        status.append("ok")
    np.savez_compressed(sys.argv[2], L=L, Z=Z, P=P, status=np.array(status))
    print(json.dumps({"n": len(paths), "ok": status.count("ok")}))


if __name__ == "__main__":
    main()
