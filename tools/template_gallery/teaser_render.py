"""Teaser draft, step 2: render helpers (MRI skin from the photo_1 camera, FLAME surfaces) on top of mrirender.py.

Display only: optional normal smoothing hides the 6 mm slice terracing in the shading; it never changes the
geometry or the error values. Smoothing is a masked Gaussian over surface neighbours (sd = width / sqrt(12)).
"""
import os
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # the repository
sys.path.insert(0, os.path.join(WT, "src"))
import mrirender as mr  # noqa: E402

SCAN = None  # Case A photo folder; set by gallery.py from --scan (private data, never in the repo)
FLAME_OPEN = None  # set by gallery.py from --flame-pkl


def smooth_normals(v, n, width_mm):
    """Masked Gaussian average of vertex normals over vertices within 3 sd (sd = width / sqrt(12))."""
    if width_mm <= 0:
        return n
    sd = width_mm / np.sqrt(12)
    tree = cKDTree(v)
    out = np.empty_like(n)
    for a in range(0, len(v), 20000):
        sl = slice(a, min(a + 20000, len(v)))
        nb = tree.query_ball_point(v[sl], r=3 * sd, workers=-1)
        for i, js in zip(range(sl.start, sl.stop), nb):
            js = np.asarray(js)
            w = np.exp(-((v[js] - v[i]) ** 2).sum(1) / (2 * sd ** 2))
            out[i] = (w[:, None] * n[js]).sum(0)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def shade_and_values(v, faces, normals, R, t, f, size, values=None, light_top=0.25):
    """Grey Lambert shade per pixel (as mrirender.render) and, if given, per-vertex values interpolated with the
    barycentric weights of the visible triangle (nan where any corner is nan). Returns shade (0..1, nan bg), vals."""
    c = (size / 2.0, size / 2.0)
    uvz = mr.project(v, R, t, f, c)
    depth, tri, bary = mr._raster(uvz, faces, size)
    hit = tri >= 0
    n_cam = normals @ R.T
    fid = tri[hit]
    nb = sum(n_cam[faces[fid, k]] * bary[hit, k:k + 1] for k in range(3))
    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
    key = np.clip(-nb[:, 2], 0, 1)
    top = np.clip(-nb[:, 1], 0, 1)
    sh = np.full((size, size), np.nan)
    sh[hit] = np.clip(0.72 * (0.8 * key + light_top * top) + 0.22, 0, 1)
    vals = None
    if values is not None:
        vals = np.full((size, size), np.nan)
        vv = sum(values[faces[fid, k]] * bary[hit, k] for k in range(3))
        vals[hit] = vv
    return sh, vals


def kate_mesh():
    m = np.load(os.path.join(SCAN, "mesh.npz"))
    return m["v_world"].astype(np.float64), m["faces"].astype(np.int64), m


def photo_camera(view="photo_1", scale=2):
    """Camera of the frontal render the photo was mapped onto, at `scale` x the 512 px resolution."""
    cam = np.load(os.path.join(SCAN, "views", view + ".npz"))
    return cam["R"], cam["t"], float(cam["f"]) * scale, int(cam["size"]) * scale


def flame_open():
    """FLAME 2023 Open (CC-BY-4.0): mean shape v_template (m) and faces, read with an allowlisted unpickler."""
    safe = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
            ("_codecs", "encode"), ("scipy.sparse._csc", "csc_matrix"), ("numpy.core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer")}

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in safe:
                raise pickle.UnpicklingError(f"{module}.{name} not allowed")
            return super().find_class(module, name)
    d = U(open(FLAME_OPEN, "rb"), encoding="latin1").load()
    return np.asarray(d["v_template"], np.float64) * 1000.0, np.asarray(d["f"], np.int64)
