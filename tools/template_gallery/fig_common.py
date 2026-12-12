"""Shared pieces of the teaser/appendix drafts: MRI-skin map images, style, colours."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import teaser_render as tr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = None  # private folder with teaser_cache.npz/.json and cached normals; set by gallery.py
VLIM = 4.0  # mm, symmetric signed scale shared by every map
CMAP = matplotlib.colormaps["RdBu_r"]
INK, INK2 = "#0b0b0b", "#52514e"
SKIN_BG = 0.0  # transparent background


def style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 7,
                         "text.color": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})


def load_cache():
    return np.load(os.path.join(DATA, "teaser_cache.npz")), json.load(open(os.path.join(DATA, "teaser_cache.json")))


class SkinView:
    """the PI's 2022 MRI skin seen from the photo_1 camera; geometry unchanged, shading normals display-smoothed."""

    def __init__(self, scale=3, normals_width=6):
        self.v, self.F, _ = tr.kate_mesh()
        self.n = np.load(os.path.join(DATA, f"_normals_w{normals_width}.npy")).astype(np.float64)
        self.R, self.t, self.f, self.size = tr.photo_camera(scale=scale)
        self.shade, _ = tr.shade_and_values(self.v, self.F, self.n, self.R, self.t, self.f, self.size)

    def crop_box(self, mask_vertices, pad=0.06):
        _, m = tr.shade_and_values(self.v, self.F, self.n, self.R, self.t, self.f, self.size,
                                   mask_vertices.astype(float))
        ys, xs = np.nonzero(m > 0.5)
        h, w = ys.max() - ys.min(), xs.max() - xs.min()
        p = int(pad * max(h, w))
        return ys.min() - p, ys.max() + p, xs.min() - p, xs.max() + p

    def values(self, vert_values):
        _, val = tr.shade_and_values(self.v, self.F, self.n, self.R, self.t, self.f, self.size, vert_values)
        return val

    def rgba(self, vert_values=None, box=None, hatch_mask=None):
        """Shaded skin; where vert_values is finite, the diverging colour modulated by the shading."""
        sh = self.shade
        img = np.zeros(sh.shape + (4,))
        g = np.nan_to_num(sh)
        img[..., :3] = (0.35 + 0.6 * g)[..., None] * np.array([0.93, 0.92, 0.90])
        img[..., 3] = np.isfinite(sh)
        if vert_values is not None:
            val = self.values(vert_values)
            ok = np.isfinite(val)
            col = CMAP(np.clip((val[ok] + VLIM) / (2 * VLIM), 0, 1))[:, :3]
            lum = (0.55 + 0.45 * g[ok])[:, None]
            img[ok, :3] = col * lum
        if hatch_mask is not None:
            hm = self.values(hatch_mask.astype(float)) > 0.5
            yy, xx = np.indices(hm.shape)
            stripe = ((yy + xx) // 6) % 3 == 0
            img[hm & stripe, :3] = img[hm & stripe, :3] * 0.72
        if box is not None:
            y0, y1, x0, x1 = box
            img = img[y0:y1, x0:x1]
        return img
