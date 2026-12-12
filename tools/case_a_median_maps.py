"""Case A supplementary figure (S4): per-vertex median error maps over the participant's four photographs.

For every method and photograph the prediction is placed exactly as in the Case A scoring (src/evaluate.py level C:
photo -> frontal render similarity, known camera, depth offset, similarity ICP against the 2022 MRI skin). Then
  row 1: signed distance of the placed points to the display surface of the 2022 skin, spread onto that surface
         with a masked Gaussian (width 12 mm, sd = width / sqrt(12), drawn where the summed weight >= 0.05);
  row 2: the same map for the method's own template (mean face in the method's tracked pose, placed by the same
         oracle), subtracted from row 1: method minus its own template.
Each drawn value is the per-vertex median over the photographs that give a value there (at least MIN_PHOTOS).
The number under each method is the Figure S1 statistic: per photograph the median of the five usable region
medians of |error| (forehead, temples, periorbital, nose, cheeks; lips and chin excluded), then the median over
photographs. It is recomputed here and checked against report/case_a.json.

Inputs and outputs contain the participant's MRI-derived surface and photographs: everything is written to OUT_DIR
(the private data folder), never to the repo. Logs print method keys and numbers only. Two figures are drawn:
fig_case_a_maps_review.png (photographs replaced by a gray box, maps on the FLAME mean, for double-blind review) and
fig_case_a_maps_camera_ready_PRIVATE.png (with the 2 x 2 photo collage, kept outside the repo until acceptance).
Review version (decided 2026-11-14): no photographs and no participant skin; the maps are transferred to the FLAME
2023 mean face (see flame_transfer).
Usage: python -I case_a_median_maps.py SCAN_DIR TEMPLATE_V2_DIR DISPLAY_NPZ CASE_A_JSON FLAME_PKL OUT_DIR [--draw-only]
  FLAME_PKL        FLAME 2023 Open model pickle (registered dataset; read with an allowlisted unpickler)
  SCAN_DIR         Case A photo folder (mesh.npz, views/photo_k.npz|png, pred_*/photo_k.npz)
  TEMPLATE_V2_DIR  Case A second GPU run (pred_<m>_mean_noeye for DECA, MICA, SMIRK)
  DISPLAY_NPZ      display-only skin surface with v, F, normals, display (lower-face fix, used by the current S4)
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import evaluate as ev  # noqa: E402
import mrirender as mr  # noqa: E402
from ageing_delta import region_masks, to_head  # noqa: E402

PHOTOS = ["photo_1", "photo_2", "photo_3", "photo_4"]
EXCLUDED = ("lips", "chin")
WIDTH_MM = 12.0
SD_MM = WIDTH_MM / np.sqrt(12.0)
MIN_WEIGHT = 0.05
MIN_PHOTOS = 3
VLIM = 4.0
S1_TOL_MM = 0.005

# key, label, (prediction dir, array) for the method, template source or None
# template sources: ("own", dir, array, drop_eyeballs) in SCAN_DIR, or ("v2", dir) = TEMPLATE_V2_DIR/dir V
METHODS = [
    ("tddfa", "3DDFA-V2", ("tddfa", "V"), ("own", "tddfa", "V_mean", False)),
    ("mediapipe", "MediaPipe", ("mediapipe", "V"), None),
    ("deca_noeye", "DECA", ("pred_deca_noeye", "V"), ("v2", "pred_deca_mean_noeye")),
    ("mica_noeye", "MICA", ("pred_mica_noeye", "V"), ("v2", "pred_mica_mean_noeye")),
    ("smirk_noeye", "SMIRK", ("pred_smirk_noeye", "V"), ("v2", "pred_smirk_mean_noeye")),
    ("gagavatar_noeye", "GAGAvatar", ("pred_gagavatar_noeye", "V"), ("own", "pred_gagavatar_noeye", "V_mean", True)),
    ("uika", "UIKA", ("pred_uika", "V"), ("own", "pred_uika", "V_mean", True)),
    ("lam", "LAM", ("pred_lam", "V"), ("own", "pred_lam", "V_mean", False)),
    ("flexavatar", "FlexAvatar", ("pred_flexavatar", "V"), ("own", "pred_flexavatar", "V_mean", True)),
]


def eyeball_free_index(scan, photo):
    """FLAME vertices kept in the _noeye predictions, matched exactly against the full GAGAvatar prediction."""
    full = np.load(os.path.join(scan, "pred_gagavatar", photo + ".npz"))["V"]
    ne = np.load(os.path.join(scan, "pred_gagavatar_noeye", photo + ".npz"))["V"]
    d, j = cKDTree(full).query(ne)
    if d.max() > 1e-6 or len(np.unique(j)) != len(ne):
        raise ValueError(f"{photo}: noeye vertices do not match the full prediction")
    return np.sort(j)


def load_vertices(path, arr):
    z = np.load(path)
    if str(z["status"]) != "ok":
        raise ValueError(f"{path}: status {z['status']}")
    return z[arr].astype(np.float64)


def place(V, cam, tgt, o):
    """Level C placement of a photo prediction, identical to evaluate.evaluate_scan for photo views."""
    R, t, f, size = cam["R"], cam["t"], float(cam["f"]), int(cam["size"])
    P0 = ev.lift_known_camera(ev.photo_to_render(V, cam["img_A"].astype(np.float64)), R, t, f, size, o)
    PB, _ = ev.fit_depth_offset(P0, R[2], tgt)
    PC, s, hit = ev.similarity_icp(PB, tgt)
    return PC, s, hit


def usable_score(d, j, regs):
    reg = {g: float(np.median(np.abs(d[regs[g][j]]))) for g in regs if regs[g][j].sum() > 20}
    return float(np.median([reg[g] for g in reg if g not in EXCLUDED]))


def spread(P, disp_tgt, display, idx, tree_idx):
    """Masked Gaussian spread of the signed distance of points P onto the display surface vertices idx."""
    d, j = disp_tgt.signed(P)
    sel = display[j]
    M = cKDTree(P[sel]).sparse_distance_matrix(tree_idx, 3 * SD_MM, output_type="coo_matrix")
    w = np.exp(-M.data ** 2 / (2 * SD_MM ** 2))
    ws = np.bincount(M.col, w, len(idx))
    num = np.bincount(M.col, w * d[sel][M.row], len(idx))
    val = np.full(len(display), np.nan, np.float32)
    ok = ws >= MIN_WEIGHT
    val[idx[ok]] = num[ok] / ws[ok]
    return val


def median_over_photos(stack):
    """Per-vertex median over photos with a value; nan where fewer than MIN_PHOTOS photos give one."""
    stack = np.asarray(stack)
    n = np.isfinite(stack).sum(0)
    out = np.full(stack.shape[1], np.nan, np.float32)
    ok = n >= MIN_PHOTOS
    out[ok] = np.nanmedian(stack[:, ok], axis=0)
    return out, n


def compute(scan, tmpl_v2, display_npz, case_a_json, out_dir):
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    o, H = mesh["o"], mesh["H"]
    regs = region_masks(to_head(tgt.v, o, H))
    dz = np.load(display_npz)
    dv, dF, display = dz["v"].astype(np.float64), dz["F"].astype(np.int64), dz["display"].astype(bool)
    disp_tgt = ev.Target(dv, dF)
    idx = np.nonzero(display)[0]
    tree_idx = cKDTree(dv[idx])
    s1 = json.load(open(case_a_json))["methods"]
    out, rep = {}, {}
    for key, label, (pdir, arr), tsrc in METHODS:
        err, diff, per_photo, scales = [], [], [], []
        for ph in PHOTOS:
            cam = np.load(os.path.join(scan, "views", ph + ".npz"))
            PC, s, hit = place(load_vertices(os.path.join(scan, pdir, ph + ".npz"), arr), cam, tgt, o)
            d, j = tgt.signed(PC)
            per_photo.append(usable_score(d, j, regs))
            scales.append({"icp_scale": round(float(s), 3), "scale_bound_hit": bool(hit)})
            e = spread(PC, disp_tgt, display, idx, tree_idx)
            err.append(e)
            if tsrc is None:
                continue
            if tsrc[0] == "v2":
                T = load_vertices(os.path.join(tmpl_v2, tsrc[1], ph + ".npz"), "V")
            else:
                T = load_vertices(os.path.join(scan, tsrc[1], ph + ".npz"), tsrc[2])
                if tsrc[3]:
                    T = T[eyeball_free_index(scan, ph)]
            TC, _, _ = place(T, cam, tgt, o)
            diff.append(e - spread(TC, disp_tgt, display, idx, tree_idx))
        score = float(np.median(per_photo))
        ref = s1[key]
        if abs(score - ref["usable_face_mm"]) > S1_TOL_MM or \
                max(abs(a - b) for a, b in zip(per_photo, ref["per_photo_usable_face_mm"])) > S1_TOL_MM:
            raise ValueError(f"{key}: recomputed {score:.3f} {per_photo} does not match S1 {ref['usable_face_mm']:.3f}")
        out[f"err_{key}"], n_err = median_over_photos(err)
        rep[key] = {"label": label, "s1_median_mm": round(score, 3), "per_photo_mm": [round(x, 3) for x in per_photo],
                    "placement": scales, "drawn_frac_err": round(float(np.isfinite(out[f"err_{key}"][display]).mean()), 3)}
        if diff:
            out[f"diff_{key}"], _ = median_over_photos(diff)
            dd = out[f"diff_{key}"][display]
            rep[key]["drawn_frac_diff"] = round(float(np.isfinite(dd).mean()), 3)
            rep[key]["diff_median_abs_mm"] = round(float(np.nanmedian(np.abs(dd))), 3)
        print(key, json.dumps({k: rep[key][k] for k in rep[key] if k not in ("label", "placement")}), flush=True)
    np.savez_compressed(os.path.join(out_dir, "s4_median_maps_PRIVATE.npz"), **out)
    json.dump({"photos": PHOTOS, "width_mm": WIDTH_MM, "sd_mm": SD_MM, "min_weight": MIN_WEIGHT,
               "min_photos": MIN_PHOTOS, "excluded": EXCLUDED, "methods": rep},
              open(os.path.join(out_dir, "s4_median_maps.json"), "w"), indent=1)


TRANSFER_MM = 8.0  # FLAME vertex takes the value of the nearest display-skin vertex with a value within this distance
TRANSFER_K = 64


def flame_open(path):
    """FLAME 2023 Open (CC-BY-4.0) mean shape v_template (mm) and faces, read with an allowlisted unpickler."""
    import pickle
    safe = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
            ("_codecs", "encode"), ("scipy.sparse._csc", "csc_matrix"), ("numpy.core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer")}

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in safe:
                raise pickle.UnpicklingError(f"{module}.{name} not allowed")
            return super().find_class(module, name)
    with open(path, "rb") as fh:
        d = U(fh, encoding="latin1").load()
    return np.asarray(d["v_template"], np.float64) * 1000.0, np.asarray(d["f"], np.int64)


def flame_transfer(scan, display_npz):
    """Correspondence display skin -> FLAME vertices (review figure: values painted on the FLAME mean, not on the
    participant's skin). The FLAME mean in GAGAvatar's tracked pose on photo 1 (eyeballs removed) is placed on the
    2022 skin by the same level C oracle; each placed FLAME vertex takes the nearest display vertex within
    TRANSFER_MM. The maps live on the skin, so the transfer is the same for every method, Gaussian ones included.
    Returns (FLAME vertex indices kept, display vertex index per kept vertex or -1)."""
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    keep = eyeball_free_index(scan, "photo_1")
    T = load_vertices(os.path.join(scan, "pred_gagavatar_noeye", "photo_1.npz"), "V_mean")[keep]
    TC, _, _ = place(T, np.load(os.path.join(scan, "views", "photo_1.npz")), tgt, mesh["o"])
    dz = np.load(display_npz)
    dist, j = cKDTree(dz["v"].astype(np.float64)).query(TC, k=TRANSFER_K, distance_upper_bound=TRANSFER_MM)
    j[~np.isfinite(dist)] = -1
    return keep, j


def transfer_values(x, j):
    """Value of the nearest display vertex (of the TRANSFER_K within TRANSFER_MM) that has a value; nan if none."""
    cand = np.where(j >= 0, x[np.maximum(j, 0)], np.nan)
    has = np.isfinite(cand)
    first = has.argmax(1)
    out = cand[np.arange(len(j)), first]
    out[~has.any(1)] = np.nan
    return out


class MeshView:
    """Lambert-shaded raster of a mesh (shading as mrirender) with per-vertex values painted on it."""

    def __init__(self, v, F, n, R, t, f, size):
        self.v, self.F, self.n, self.R, self.t, self.f, self.size = v, F, n, R, t, f, size
        self.shade, _ = self._raster()

    def _raster(self, values=None):
        c = (self.size / 2.0, self.size / 2.0)
        uvz = mr.project(self.v, self.R, self.t, self.f, c)
        _, tri, bary = mr._raster(uvz, self.F, self.size)
        hit = tri >= 0
        fid = tri[hit]
        nb = sum((self.n @ self.R.T)[self.F[fid, k]] * bary[hit, k:k + 1] for k in range(3))
        nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
        sh = np.full((self.size, self.size), np.nan)
        sh[hit] = np.clip(0.72 * (0.8 * np.clip(-nb[:, 2], 0, 1) + 0.25 * np.clip(-nb[:, 1], 0, 1)) + 0.22, 0, 1)
        vals = None
        if values is not None:
            vals = np.full((self.size, self.size), np.nan)
            vals[hit] = sum(values[self.F[fid, k]] * bary[hit, k] for k in range(3))
        return sh, vals

    def crop_box(self, mask, pad=0.1):
        _, m = self._raster(mask.astype(float))
        ys, xs = np.nonzero(m > 0.5)
        p = int(pad * max(ys.max() - ys.min(), xs.max() - xs.min()))
        return ys.min() - p, ys.max() + p, xs.min() - p, xs.max() + p

    def rgba(self, values, box, cmap):
        g = np.nan_to_num(self.shade)
        img = np.zeros(self.shade.shape + (4,))
        img[..., :3] = (0.35 + 0.6 * g)[..., None] * np.array([0.93, 0.92, 0.90])
        img[..., 3] = np.isfinite(self.shade)
        _, val = self._raster(values)
        ok = np.isfinite(val)
        img[ok, :3] = cmap(np.clip((val[ok] + VLIM) / (2 * VLIM), 0, 1))[:, :3] * (0.55 + 0.45 * g[ok])[:, None]
        y0, y1, x0, x1 = box
        return img[y0:y1, x0:x1]


def skin_view(display_npz, cam, scale=3):
    """The participant's display skin seen from the photo-1 frontal camera (camera-ready figure)."""
    dz = np.load(display_npz)
    return MeshView(dz["v"].astype(np.float64), dz["F"].astype(np.int64), dz["normals"].astype(np.float64),
                    cam["R"], cam["t"], float(cam["f"]) * scale, int(cam["size"]) * scale)


def flame_view(flame_pkl, keep, size=1536):
    """The FLAME 2023 mean face (eyeball vertices dropped), frontal camera at 600 mm (review figure)."""
    v, F = flame_open(flame_pkl)
    m = np.full(len(v), -1)
    m[keep] = np.arange(len(keep))
    F = m[F]
    F = F[(F >= 0).all(1)]
    v = v[keep]
    c = v.mean(0)
    R, t = mr.look_at(c + np.array([0.0, 0.0, 600.0]), c, np.array([0.0, 1.0, 0.0]))
    f = size * 600.0 / (1.35 * np.ptp(v[:, 1]))
    return MeshView(v, F, mr.vertex_normals(v, F), R, t, f, size)


def draw(scan, display_npz, out_dir, withhold, flame_pkl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from PIL import Image
    ink, ink2 = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "text.color": ink})
    cmap = matplotlib.colormaps["RdBu_r"]
    c = np.load(os.path.join(out_dir, "s4_median_maps_PRIVATE.npz"))
    js = json.load(open(os.path.join(out_dir, "s4_median_maps.json")))
    dz = np.load(display_npz)
    if withhold:  # review: values transferred to the FLAME mean, the participant's skin shape is not shown
        keep, j = flame_transfer(scan, display_npz)
        sv = flame_view(flame_pkl, keep)

        def vals(x):
            return transfer_values(np.asarray(x, np.float64), j)
        box = sv.crop_box((j >= 0).any(1), pad=0.12)
        print("flame transfer: kept", len(keep), "with a skin vertex", int((j >= 0).any(1).sum()), flush=True)
    else:
        sv = skin_view(display_npz, np.load(os.path.join(scan, "views", "photo_1.npz")))
        vals = np.asarray
        box = sv.crop_box(dz["display"].astype(bool))

    fig = plt.figure(figsize=(7.0, 6.9))
    gs = fig.add_gridspec(4, 6, width_ratios=[1, 1, 1, 1, 1, 0.08], left=0.005, right=0.935, top=0.95, bottom=0.075,
                          wspace=0.04, hspace=0.16)
    gs.update(bottom=0.09)
    if withhold:  # double-blind review version: no photograph of the participant
        ax = fig.add_subplot(gs[0:2, 0])
        ax.add_patch(plt.Rectangle((0.03, 0.12), 0.94, 0.76, color="#d9d8d5", transform=ax.transAxes))
        ax.text(0.5, 0.5, "Photographs\nwithheld\nfor review", ha="center", va="center", color=ink2, fontsize=7,
                transform=ax.transAxes)
        ax.axis("off")
    else:
        ims = [np.asarray(Image.open(os.path.join(scan, "views", ph + ".png")).convert("RGB"))[100:420, 70:440]
               for ph in PHOTOS]
        gap = np.full((ims[0].shape[0], 8, 3), 255, np.uint8)
        rows = [np.hstack([ims[0], gap, ims[1]]), np.hstack([ims[2], gap, ims[3]])]
        mosaic = np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
        ax = fig.add_subplot(gs[0:2, 0])
        ax.imshow(mosaic)
        h, w = ims[0].shape[:2]
        for i in range(4):
            ax.text((i % 2) * (w + 8) + 12, (i // 2) * (h + 8) + 12, str(i + 1), va="top", color="w", fontsize=6.5,
                    weight="bold")
        ax.set_title("input photos 1 to 4", color=ink2)
        ax.axis("off")
    slots = [(0, 1), (0, 2), (0, 3), (0, 4), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]
    for (key, label, _, tsrc), (r, k) in zip(METHODS, slots):
        e = js["methods"][key]
        ax = fig.add_subplot(gs[r, k])
        ax.imshow(sv.rgba(vals(c[f"err_{key}"]), box, cmap), interpolation="lanczos")
        ax.set_title(f"{label}   {e['s1_median_mm']:.2f} mm", pad=2)
        ax.axis("off")
        ax = fig.add_subplot(gs[r + 1, k])
        if tsrc is None:
            ax.text(0.5, 0.5, f"{label}:\nno template", ha="center", va="center", color=ink2, transform=ax.transAxes)
        else:
            ax.imshow(sv.rgba(vals(c[f"diff_{key}"]), box, cmap), interpolation="lanczos")
            ax.set_title("minus its template", pad=2, color=ink2, fontsize=6.3)
        ax.axis("off")
    cax = fig.add_subplot(gs[:, 5])
    cb = fig.colorbar(ScalarMappable(Normalize(-VLIM, VLIM), cmap), cax=cax, ticks=range(-4, 5, 2))
    cb.set_label("signed distance (mm);  red: outside, blue: inside", fontsize=6.5)
    cb.outline.set_visible(False)
    fig.text(0.005, 0.006,
             "Rows 1 and 3: signed error of the avatar surface against the participant's 2022 MRI skin after the same "
             "oracle placement as the benchmark (red: avatar outside the skin).\n"
             "Rows 2 and 4: the same map minus the map of the method's own template (its mean face in the same pose, "
             "placed the same way); red: the avatar sits further out than its template.\n"
             f"Each colour is the per-point median over the 4 photos (shown where at least {MIN_PHOTOS} photos give a "
             f"value); errors spread with a Gaussian of width {WIDTH_MM:.0f} mm.\nNumber: median over the 4 photos of the "
             "median |error| over forehead, temples, periorbital, nose and cheeks (as in Figure S1); lips and chin are "
             "drawn but not scored.\n"
             + ("Values are computed on the participant's MRI skin and painted on the FLAME 2023 mean face."
                if withhold else "The skin under lips and chin is a display-only smoothed surface."),
             fontsize=5.4, color=ink2, linespacing=1.35)
    path = os.path.join(out_dir, "fig_case_a_maps_review.png" if withhold else "fig_case_a_maps_camera_ready_PRIVATE.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(path)


def draw_compact(scan, display_npz, out_dir):
    """Camera-ready compact layout for a full-width figure* (17.5 cm): photo collage, then 9 method columns with
    error (row 1) and method minus template (row 2), one horizontal colorbar; no footer (the caption carries it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from PIL import Image
    ink, ink2 = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "text.color": ink})
    cmap = matplotlib.colormaps["RdBu_r"]
    c = np.load(os.path.join(out_dir, "s4_median_maps_PRIVATE.npz"))
    js = json.load(open(os.path.join(out_dir, "s4_median_maps.json")))
    sv = skin_view(display_npz, np.load(os.path.join(scan, "views", "photo_1.npz")))
    drawn = np.zeros(len(sv.v), bool)
    for k in c.files:
        drawn |= np.isfinite(c[k])
    box = sv.crop_box(drawn, pad=0.015)
    ph, pw = box[1] - box[0], box[3] - box[2]

    W = 6.89  # 17.5 cm
    left_col, gap, right = 0.9, 0.22, 0.02
    cw = (W - left_col - gap - right) / 9  # inches per method column
    fh = cw * ph / pw  # face panel height
    head, mid, cbar_h, bottom = 0.30, 0.06, 0.40, 0.04
    H = head + 2 * fh + mid + cbar_h + bottom
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):  # inches from top-left
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    ims = [np.asarray(Image.open(os.path.join(scan, "views", p + ".png")).convert("RGB"))[95:425, 120:390]
           for p in PHOTOS]
    g = 6
    hh, ww = ims[0].shape[:2]
    mosaic = np.full((2 * hh + g, 2 * ww + g, 3), 255, np.uint8)
    for i, im in enumerate(ims):
        y0, x0 = (i // 2) * (hh + g), (i % 2) * (ww + g)
        mosaic[y0:y0 + hh, x0:x0 + ww] = im
    mh = left_col * mosaic.shape[0] / mosaic.shape[1]
    ax = axes(0.0, head + fh + mid / 2 - mh / 2, left_col, mh)
    ax.imshow(mosaic)
    for i in range(4):
        ax.text((i % 2) * (ww + g) + 10, (i // 2) * (hh + g) + 10, str(i + 1), va="top", color="w", fontsize=6,
                weight="bold")
    ax.set_title("Input photos", color=ink, fontsize=6.5, pad=2)
    ax.axis("off")
    for i, (key, label, _, tsrc) in enumerate(METHODS):
        x = left_col + gap + i * cw
        e = js["methods"][key]
        ax = axes(x, head, cw, fh)
        ax.imshow(sv.rgba(c[f"err_{key}"], box, cmap), interpolation="lanczos")
        ax.set_title(f"{label}\n{e['s1_median_mm']:.2f} mm", fontsize=6.5, pad=2, linespacing=1.15)
        ax.axis("off")
        ax = axes(x, head + fh + mid, cw, fh)
        if tsrc is None:
            ax.text(0.5, 0.5, "No default\nface", ha="center", va="center", color=ink2, fontsize=6.3,
                    transform=ax.transAxes)
        else:
            ax.imshow(sv.rgba(c[f"diff_{key}"], box, cmap), interpolation="lanczos")
        ax.axis("off")
    x0 = left_col + gap
    fig.text((x0 - 0.01) / W, 1 - (head + fh / 2) / H, "Error vs\nMRI skin", rotation=90, ha="right",
             va="center", fontsize=6.3, color=ink, linespacing=1.1)
    fig.text((x0 - 0.01) / W, 1 - (head + 1.5 * fh + mid) / H, "Minus its\ndefault face", rotation=90, ha="right",
             va="center", fontsize=6.3, color=ink, linespacing=1.1)
    cax = axes(x0 + 2.5 * cw, head + 2 * fh + mid + 0.10, 4 * cw, 0.07)
    cb = fig.colorbar(ScalarMappable(Normalize(-VLIM, VLIM), cmap), cax=cax, orientation="horizontal",
                      ticks=range(-4, 5, 2))
    cb.set_label("Signed distance (mm); red: outside the skin (top row) or the default face (bottom row)",
                 fontsize=6.0, labelpad=1.5)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.outline.set_visible(False)
    path = os.path.join(out_dir, "fig_case_a_maps_compact_camera_ready_PRIVATE.png")
    fig.savefig(path, dpi=400)
    plt.close(fig)
    print(path, f"{W:.2f} x {H:.2f} in")


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(a) != 6:
        raise SystemExit(__doc__)
    scan, tmpl_v2, display_npz, case_a_json, flame_pkl, out_dir = a
    os.makedirs(out_dir, exist_ok=True)
    if "--draw-only" not in sys.argv:
        compute(scan, tmpl_v2, display_npz, case_a_json, out_dir)
    for withhold in (True, False):  # review version (no photos, FLAME mean) and camera-ready version
        draw(scan, display_npz, out_dir, withhold, flame_pkl)
    draw_compact(scan, display_npz, out_dir)


if __name__ == "__main__":
    main()
