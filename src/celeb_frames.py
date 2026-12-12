"""Frames of the photo arm: from a method's image-pixel output to the model's mean-shape frame in mm.

Every runner stores V and V_mean in image pixels with x right, y DOWN and z toward the viewer. That frame is the
mirror image of the model frames (FLAME, BFM: x to the subject's left = image right, y UP, z out of the face).
A similarity (rotation, scale, translation) cannot undo a mirror: fitted to a mirrored template it returns a
scale about a fifth too small and a meaningless rotation. Until 2026-11-15 the photo arm made exactly that
mistake; `to_model_handedness` and the fit check in `mean_frame` exist so that it cannot happen silently again.
"""
import numpy as np

from celeb_s1_metrics import umeyama, apply

FLIP_Y = np.array([1.0, -1.0, 1.0])
# Template-to-mean fit rms as a fraction of the mean shape's rms radius. Measured on the photo arm: 0.01 to 0.14
# for correct templates (they differ from the neutral mean by expression and jaw), 0.62 for a mirrored one.
MAX_FIT_RMS_REL = 0.35


def to_model_handedness(X):
    """Image pixels (y down) -> the same pixels with y up: a right-handed frame like the model's."""
    return np.asarray(X, np.float64) * FLIP_Y


def mean_frame(template, mean_mm):
    """Similarity (s, R, t) mapping a template (model-handed, pixels) onto the mean shape (mm), checked.

    Raises if the fit is poor, which is what a mirrored or mismatched template produces."""
    T = umeyama(template, mean_mm)
    rms = float(np.sqrt(((apply(T, template) - mean_mm) ** 2).sum(1).mean()))
    radius = float(np.sqrt(((mean_mm - mean_mm.mean(0)) ** 2).sum(1).mean()))
    if rms > MAX_FIT_RMS_REL * radius:
        raise ValueError(f"template does not fit the mean shape (rms {rms:.1f} mm, radius {radius:.1f} mm): "
                         "mirrored frame or wrong vertex order")
    return T


def mesh_residual(V, Vm, mean_mm, idx=None):
    """Identity residual of a mesh method: V (image px) aligned onto its own template Vm (image px) over the
    vertices idx, carried into the mean-shape frame. Returns (n_idx, 3) in mm at the size of the mean shape."""
    V, Vm = to_model_handedness(V), to_model_handedness(Vm)
    idx = np.arange(len(V)) if idx is None else idx
    Va = apply(umeyama(V[idx], Vm[idx]), V)
    s, R, _ = mean_frame(Vm[idx], mean_mm[idx])
    return (s * (Va - Vm) @ R.T)[idx]
