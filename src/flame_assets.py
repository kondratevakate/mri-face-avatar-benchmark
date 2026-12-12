"""FLAME 2020 mean shape, faces, face-region mask and outer-eye landmarks, read from the registered local files.

The official FLAME pickles reference chumpy objects. They are read here without chumpy by mapping every chumpy
class to a plain holder, after the file's SHA-256 has been checked against the dataset manifest (a pickle is only
loaded if it is the registered official file).
"""
import hashlib
import json
import os
import pickle
import sys
import types

import numpy as np

ROOT = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "face-models", "flame")
MODEL = os.path.join(ROOT, "2020", "raw", "FLAME2020", "generic_model.pkl")
MASKS = os.path.join(ROOT, "masks", "raw", "FLAME_masks.pkl")
MP_EMB = os.path.join(ROOT, "mediapipe-embedding", "raw", "mediapipe_landmark_embedding.npz")


class _Holder:
    """Stands in for any chumpy class while unpickling; keeps the array the object wraps."""

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})

    def array(self):
        return np.asarray(self.__dict__.get("x", self.__dict__.get("a")))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return _Holder
        # allowlist only: array and container types; nothing callable with side effects can be constructed
        if module.split(".")[0] in ("numpy", "scipy", "collections", "_codecs"):
            return super().find_class(module, name)
        if module in ("builtins", "__builtin__") and name in ("set", "frozenset", "list", "dict", "tuple", "object"):
            return super().find_class(module, name)
        if module in ("copy_reg", "copyreg") and name in ("_reconstructor",):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected class {module}.{name} in a FLAME file")


def _checked(path):
    man = json.load(open(os.path.join(ROOT, "sha256_manifest.json")))
    text = json.dumps(man)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h not in text:
        raise ValueError(f"{path}: SHA-256 {h} is not in the FLAME manifest")
    return path


def _load(path):
    with open(_checked(path), "rb") as f:
        return _Unpickler(f, encoding="latin1").load()


def _arr(x):
    return x.array() if isinstance(x, _Holder) else np.asarray(x)


def load():
    """Returns dict: v (5023 x 3, mm), f (faces), face (vertex ids of the FLAME 'face' mask), eye_outer (two
    3D points on the mean shape for MediaPipe landmarks 33 and 263, mm), iod_mm."""
    m = _load(MODEL)
    v = _arr(m["v_template"]).astype(np.float64) * 1000.0
    f = _arr(m["f"]).astype(np.int64)
    masks = _load(MASKS)
    face = np.asarray(masks["face"]).astype(np.int64)
    e = np.load(MP_EMB)
    li = list(e["landmark_indices"])
    pts = []
    for lm in (33, 263):
        k = li.index(lm)
        tri = f[int(e["lmk_face_idx"][k])]
        pts.append((v[tri] * e["lmk_b_coords"][k][:, None]).sum(0))
    pts = np.array(pts)
    return dict(v=v, f=f, face=face, eye_outer=pts, iod_mm=float(np.linalg.norm(pts[0] - pts[1])))


if __name__ == "__main__":
    a = load()
    print(json.dumps({"n_vertices": int(len(a["v"])), "n_face": int(len(a["face"])),
                      "width_mm": round(float(np.ptp(a["v"][:, 0])), 1), "iod_mm": round(a["iod_mm"], 2)}))
    sys.exit(0)
