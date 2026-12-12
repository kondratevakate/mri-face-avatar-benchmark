"""Render gallery: each avatar method next to its own mean-face template (case A, photo_1).

Not part of the repo (private data folder). Usage:
  python fig_gallery.py [--run deca=DIR] [--run mica=DIR] [--run smirk=DIR] [--out PNG]
DIR is a case-A prediction folder holding photo_1.npz with V and V_mean (the current gpu/run_*.py outputs). Without
--run, DECA, MICA and SMIRK use kate_photos/pred_<method> when its photo_1.npz has V_mean; otherwise their template
cells stay empty. When a run is used, BOTH the method and its template come from that run (eyeballs stripped here),
so the pair is always one model call.
Faces shown: the participant (consented) and identity-free templates only. Nothing from SIMON, MyConnectome, IXI, MIDA.

Geometry: every surface is placed on the 2022 MRI skin by level C (lift with the known photo camera, depth offset,
trimmed similarity ICP; same code as evaluate.py), the template independently of its method, as it is scored. Cached
level-C points come from ../teaser_cache.npz; the two templates not cached there (FlexAvatar, UIKA) are aligned here.
FLAME geometry is drawn without eyeballs (tools/strip_eyeballs.py index). Mesh methods are drawn as meshes; Gaussian
avatars (GAGAvatar, LAM, UIKA, FlexAvatar) and their templates are drawn as shaded centre splats (discs with
PCA normals from 12 neighbours), so each column compares like with like. Shading = the teaser's grey Lambert.
Difference row: signed distance from each template point to the nearest method point along the template normal
(positive = method outside the template), then a masked Gaussian over template points (width 12 mm, sd = width /
sqrt(12)), drawn inside an ellipse spanned by the seven MRI face regions.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_common as fc  # noqa: E402
import teaser_render as tr  # noqa: E402

sys.path.insert(0, os.path.join(tr.WT, "src"))
import evaluate as ev  # noqa: E402
import mrirender as mr  # noqa: E402
from ageing_delta import to_head  # noqa: E402

ANALYSIS = os.path.join(tr.WT, "artifacts", "night-20261108", "analysis-v4", "paper_analysis.json")
VIEW = "photo_1"
SCALE = 3
WIDTH_MM = 12.0
SD = WIDTH_MM / np.sqrt(12)
VLIM = 3.0  # mm, shared signed scale of the difference row
GREY = np.array([0.86, 0.85, 0.83])

# label, kind, (dir, key) of the method, (dir, key) of the template or None, cache keys (method, template),
# benchmark keys from paper/make_tables.py METHODS (method, template) and H3_KEY
COLS = [
    ("3DDFA-V2", "mesh", ("tddfa", "V"), ("tddfa", "V_mean"), ("tddfa", "tddfa_mean"), ("tddfa", "meanface"), "tddfa"),
    ("DECA", "mesh", ("pred_deca_noeye", "V"), None, ("deca", None), ("deca_noeye", "deca_mean_noeye"), "deca_noeye"),
    ("MICA", "mesh", ("pred_mica_noeye", "V"), None, ("mica", None), ("mica_noeye", "mica_mean_noeye"), "mica_noeye"),
    ("SMIRK", "mesh", ("pred_smirk_noeye", "V"), None, ("smirk", None), ("smirk_noeye", "smirk_mean_noeye"),
     "smirk_noeye"),
    ("GAGAvatar", "splat", ("pred_gagavatar_noeye", "V"), ("pred_gagavatar", "V_mean"), ("gagavatar", "flame_mean"),
     ("gagavatar_noeye", "gagavatar_mean_noeye"), "gagavatar_noeye"),
    ("UIKA", "splat", ("pred_uika", "V"), ("pred_uika", "V_mean"), ("uika", "uika_mean"), ("uika", "uika_mean"),
     "uika"),
    ("LAM", "splat", ("pred_lam", "V"), ("pred_lam", "V_mean"), ("lam", "lam_mean"), ("lam", "lam_mean"), "lam"),
    ("FlexAvatar", "splat", ("pred_flexavatar", "V"), ("pred_flexavatar", "V_mean"),
     ("flexavatar", "flexavatar_mean"), ("flexavatar", "flexavatar_mean"), "flexavatar"),
]


def eyeball_free_index():
    full = np.load(os.path.join(tr.SCAN, "pred_gagavatar", VIEW + ".npz"))["V"]
    ne = np.load(os.path.join(tr.SCAN, "pred_gagavatar_noeye", VIEW + ".npz"))["V"]
    d, j = cKDTree(full).query(ne)
    if d.max() > 1e-6 or len(np.unique(j)) != len(ne):
        raise SystemExit("noeye vertices do not match the full prediction")
    return np.sort(j)


def level_c(V, tgt, cam, o):
    R, t, f, size, A = cam
    P0 = ev.lift_known_camera(ev.photo_to_render(V, A), R, t, f, size, o)
    PB, _ = ev.fit_depth_offset(P0, R[2], tgt)
    PC, s, hit = ev.similarity_icp(PB, tgt)
    if hit:
        raise SystemExit("level-C scale bound hit")
    return PC


RERUNNABLE = ("deca", "mica", "smirk")  # case-A runs predate V_mean; filled from a newer run when one is given/found


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="METHOD=DIR",
                    help="case-A prediction folder with photo_1.npz holding V and V_mean (deca, mica or smirk)")
    ap.add_argument("--scan", required=True, help="Case A photo folder (kate_photos; private)")
    ap.add_argument("--flame-pkl", required=True)
    ap.add_argument("--teaser-cache", required=True, help="teaser_cache.npz (level-C points, private data folder)")
    ap.add_argument("--gallery-cache", required=True, help="gallery_cache.npz (aligned templates, private)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr.SCAN, tr.FLAME_OPEN = a.scan, a.flame_pkl
    fc.DATA = os.path.dirname(os.path.abspath(a.teaser_cache))  # teaser_cache.json and cached normals
    runs = {}
    for r in a.run:
        m, _, d = r.partition("=")
        if m not in RERUNNABLE or not d:
            raise SystemExit(f"--run expects one of {RERUNNABLE}=DIR, got {r!r}")
        if not os.path.isfile(os.path.join(d, VIEW + ".npz")):
            raise SystemExit(f"--run {m}: {d} has no {VIEW}.npz")
        runs[m] = d
    for m in RERUNNABLE:  # default location: picked up automatically once the new outputs land there
        if m not in runs:
            runs[m] = os.path.join(tr.SCAN, "pred_" + m)
    return a, runs


def run_with_template(d):
    """photo_1.npz of a run folder if it is ok and holds V_mean, else None."""
    f = os.path.join(d, VIEW + ".npz")
    if not os.path.isfile(f):
        return None
    z = np.load(f)
    if str(z["status"]) != "ok" or "V_mean" not in z.files:
        return None
    if len(z["V"]) != 5023 or len(z["V_mean"]) != 5023:
        raise SystemExit(f"{f}: expected FLAME 5023 vertices in V and V_mean")
    return f


def load_points(runs, explicit, args):
    """Level-C points per cache key and the per-column entries. Columns in RERUNNABLE take both surfaces from a run
    with V_mean; the cache key carries the file hash, so a new run is never confused with an old one."""
    cols = [list(c) for c in COLS]
    extra = {}
    for c in cols:
        m = c[4][0]
        if m not in RERUNNABLE:
            continue
        f = run_with_template(runs[m])
        if f is None:
            if m in explicit:
                raise SystemExit(f"--run {m}: {runs[m]} has no ok {VIEW}.npz with V_mean")
            print(f"{m}: no V_mean in {runs[m]}, template cell left empty", flush=True)
            continue
        h = hashlib.sha1(open(f, "rb").read()).hexdigest()[:10]
        km, kt = f"{m}@{h}", f"{m}_mean@{h}"
        c[3] = (f, "V_mean")
        c[4] = (km, kt)
        extra[km], extra[kt] = (f, "V"), (f, "V_mean")
        print(f"{m}: method and template from {f}", flush=True)
    cache = np.load(args.teaser_cache)
    pts = {k[4:]: cache[k].astype(np.float64) for k in cache.files if k.startswith("pts_")}
    own = args.gallery_cache
    if os.path.exists(own):
        z = np.load(own)
        pts.update({k: z[k].astype(np.float64) for k in z.files})
    need = [(c[4][1], (os.path.join(tr.SCAN, c[3][0], VIEW + ".npz"), c[3][1])) for c in cols
            if c[4][1] and c[4][1] not in pts and c[4][1] not in extra]
    need += [(k, src) for k, src in extra.items() if k not in pts]
    if need:
        mesh = np.load(os.path.join(tr.SCAN, "mesh.npz"))
        tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
        camz = np.load(os.path.join(tr.SCAN, "views", VIEW + ".npz"))
        cam = (camz["R"], camz["t"], float(camz["f"]), int(camz["size"]), camz["img_A"].astype(np.float64))
        keep = eyeball_free_index()
        new = {}
        for key, (f, arr) in need:
            V = np.load(f)[arr].astype(np.float64)
            if len(V) == 5023:
                V = V[keep]
            new[key] = level_c(V, tgt, cam, mesh["o"])
            print("aligned", key, flush=True)
        if os.path.exists(own):
            new.update({k: v for k, v in np.load(own).items() if k not in new})
        np.savez_compressed(own, **{k: v.astype(np.float32) for k, v in new.items()})
        pts.update(new)
    return pts, [tuple(c) for c in cols]


def faces_for(n):
    """Triangles for a mesh method with n vertices: BFM (3DDFA-V2) or FLAME without eyeballs."""
    if n == 38365:
        return np.load(os.path.join(tr.SCAN, "tddfa", "bfm.npz"))["tri"].astype(np.int64)
    _, F = tr.flame_open()
    keep = eyeball_free_index()
    if n != len(keep):
        raise SystemExit(f"no faces for {n} vertices")
    remap = -np.ones(5023, np.int64)
    remap[keep] = np.arange(len(keep))
    G = remap[F]
    return G[(G >= 0).all(1)]


def camera():
    R, t, f, size = tr.photo_camera(VIEW, scale=SCALE)
    return R, t, f, size


def pca_normals(P, C, k=12):
    _, nb = cKDTree(P).query(P, k=k, workers=-1)
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    n = Vt[:, 2, :]
    flip = np.einsum("ij,ij->i", n, C - P) < 0
    n[flip] *= -1
    return n


def lambert(n_cam):
    key = np.clip(-n_cam[:, 2], 0, 1)
    top = np.clip(-n_cam[:, 1], 0, 1)
    return np.clip(0.72 * (0.8 * key + 0.25 * top) + 0.22, 0, 1)


def splat(P, n, cam, rgb):
    """Z-buffered disc splats; radius per point = mean distance to its 6 nearest neighbours (0.5 to 8 mm).
    Depth inside a disc follows the disc plane, so overlapping discs intersect like a surface."""
    R, t, f, size = cam
    uvz = mr.project(P, R, t, f, (size / 2.0, size / 2.0))
    d, _ = cKDTree(P).query(P, k=7, workers=-1)
    r_mm = np.clip(1.0 * d[:, 1:].mean(1), 0.5, 8.0)
    rpx = r_mm * f / uvz[:, 2]
    nc = n @ R.T
    sh = lambert(nc)
    nz = np.minimum(nc[:, 2], -0.15)
    u0, v0 = np.floor(uvz[:, 0]).astype(int), np.floor(uvz[:, 1]).astype(int)
    rmax = int(np.ceil(rpx.max()))
    pix, dep, idx = [], [], []
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            sel = np.nonzero(dx * dx + dy * dy <= rpx ** 2)[0]
            if not len(sel):
                continue
            x, y = u0[sel] + dx, v0[sel] + dy
            ok = (x >= 0) & (y >= 0) & (x < size) & (y < size)
            sel, x, y = sel[ok], x[ok], y[ok]
            mm = uvz[sel, 2] / f  # mm per px at the point
            dz = -(dx * nc[sel, 0] + dy * nc[sel, 1]) * mm / nz[sel]
            dz = np.clip(dz, -r_mm[sel], r_mm[sel])
            pix.append(y * size + x), dep.append(uvz[sel, 2] + dz), idx.append(sel)
    pix, dep, idx = np.concatenate(pix), np.concatenate(dep), np.concatenate(idx)
    o = np.lexsort((dep, pix))
    pix, idx = pix[o], idx[o]
    first = np.r_[True, pix[1:] != pix[:-1]]
    pix, idx = pix[first], idx[first]
    img = np.zeros((size * size, 4))
    img[pix, :3] = np.clip(rgb[idx] * (0.35 + 0.7 * sh[idx])[:, None], 0, 1)
    img[pix, 3] = 1
    return img.reshape(size, size, 4)


def mesh_render(V, F, cam, rgb):
    R, t, f, size = cam
    n = mr.vertex_normals(V, F)
    C = -R.T @ t
    if np.einsum("ij,ij->i", n, C - V).mean() < 0:
        n = -n
    sh, _ = tr.shade_and_values(V, F, n, R, t, f, size)
    out = np.zeros(sh.shape + (4,))
    out[..., 3] = np.isfinite(sh)
    g = np.nan_to_num(sh)
    for k in range(3):
        _, ch = tr.shade_and_values(V, F, n, R, t, f, size, rgb[:, k])
        out[..., k] = np.nan_to_num(ch) * (0.35 + 0.7 * g)
    out[..., :3] = np.clip(out[..., :3], 0, 1)
    return out, n


def signed_difference(T, nT, M, face):
    """Template-surface map of the method: nearest method point, offset along the template normal, masked Gaussian
    smoothing over template points (only points with a method point within 5 mm and inside the face mask)."""
    d, j = cKDTree(M).query(T, workers=-1)
    raw = np.einsum("ij,ij->i", nT, M[j] - T)
    ok = (d < 5.0) & face
    tree = cKDTree(T[ok])
    out = np.full(len(T), np.nan)
    rv = raw[ok]
    nb = tree.query_ball_point(T[face], r=3 * SD, workers=-1)
    for i, js in zip(np.nonzero(face)[0], nb):
        if len(js) < 3:
            continue
        js = np.asarray(js)
        w = np.exp(-((T[ok][js] - T[i]) ** 2).sum(1) / (2 * SD ** 2))
        out[i] = (w * rv[js]).sum() / w.sum()
    return out


def colour(vals):
    rgb = np.tile(GREY, (len(vals), 1))
    ok = np.isfinite(vals)
    rgb[ok] = fc.CMAP(np.clip((vals[ok] + VLIM) / (2 * VLIM), 0, 1))[:, :3] * 1.08
    return np.clip(rgb, 0, 1)


def main():
    args, runs = parse_args()
    explicit = {r.partition("=")[0] for r in args.run}
    fc.style(plt)
    pts, cols = load_points(runs, explicit, args)
    an = json.load(open(ANALYSIS))
    M, H3 = an["methods_level_c"], an["h3_vs_mean_face"]
    mesh = np.load(os.path.join(tr.SCAN, "mesh.npz"))
    cache = np.load(args.teaser_cache)
    face7 = cache["face7"]
    mri = cKDTree(mesh["v_world"].astype(np.float64))
    cam = camera()
    C = -cam[0].T @ cam[1]
    hm = to_head(mesh["v_world"].astype(np.float64), mesh["o"], mesh["H"])[face7]
    lo, hi = np.percentile(hm, 1, 0), np.percentile(hm, 99, 0)
    ctr, ax_ = (lo + hi) / 2, (hi - lo) / 2

    def in_face(T):
        """Smooth face mask: the ellipse (head frame, lateral x vertical) spanned by the seven MRI face regions,
        front of the head only. An ellipse, not the region boxes, so the drawn map has no square edges."""
        h = to_head(T, mesh["o"], mesh["H"])
        e = ((h[:, 0] - ctr[0]) / ax_[0]) ** 2 + ((h[:, 1] - ctr[1]) / ax_[1]) ** 2
        return (e <= 1.0) & (h[:, 2] > lo[2])
    sv = fc.SkinView(scale=SCALE, normals_width=12)
    y0, y1, x0, x1 = sv.crop_box(face7, pad=0.10)
    h = y1 - y0
    x0, x1 = (x0 + x1) // 2 - int(0.42 * h), (x0 + x1) // 2 + int(0.42 * h)  # fixed 0.84 aspect for every panel
    box = (y0, y1, x0, x1)
    def crop(im):
        im = im[y0:y1, x0:x1].copy()
        a = im[..., 3:4]
        im[..., :3] = im[..., :3] * a + (1 - a)  # composite on white: no dark fringe under lanczos
        im[..., 3] = 1
        return im

    panels, stats = [], []
    for lab, kind, _, tsrc, (km, kt), (bm, bt), h3 in cols:
        P = pts[km]
        T = pts[kt] if kt else None
        if kind == "mesh":
            F = faces_for(len(P))
            top, _ = mesh_render(P, F, cam, np.tile(GREY, (len(P), 1)))
            if T is not None:
                bot, nT = mesh_render(T, F, cam, np.tile(GREY, (len(T), 1)))
        else:
            top = splat(P, pca_normals(P, C), cam, np.tile(GREY, (len(P), 1)))
            if T is not None:
                nT = pca_normals(T, C)
                bot = splat(T, nT, cam, np.tile(GREY, (len(T), 1)))
        diff = dmap = None
        if T is not None:
            face = in_face(T)
            dmap = signed_difference(T, nT, P, face)
            diff = mesh_render(T, F, cam, colour(dmap))[0] if kind == "mesh" else splat(T, nT, cam, colour(dmap))
            q = np.nanpercentile(np.abs(dmap), [50, 95])
            print(f"{lab}: |difference| median {q[0]:.2f} mm, 95th pct {q[1]:.2f} mm", flush=True)
        panels.append((lab, crop(top), crop(bot) if T is not None else None, crop(diff) if diff is not None else None))
        stats.append((M[bm]["median_abs_mm"], M[bt]["median_abs_mm"], H3[h3]))

    photo = np.asarray(Image.open(os.path.join(tr.SCAN, "views", VIEW + ".png")).convert("RGB"))
    photo = np.asarray(Image.fromarray(photo).resize((photo.shape[1] * SCALE, photo.shape[0] * SCALE),
                                                     Image.LANCZOS))[y0:y1, x0:x1]

    ncol = len(cols) + 1
    W = 7.0
    left, right, gap = 0.012, 0.004, 0.004
    cw = (1 - left - right - gap * (ncol - 1)) / ncol
    aspect = (y1 - y0) / (x1 - x0)
    ph_in = cw * W * aspect
    title_h = 0.0  # no title: the caption says what the figure shows
    hdr, txt, cbar = 0.22 + title_h, 0.42, 0.62
    Hin = hdr + 2 * ph_in + txt + ph_in + cbar
    fig = plt.figure(figsize=(W, Hin))
    fy = lambda inch: 1 - inch / Hin  # noqa: E731
    rows_top = [hdr, hdr + ph_in, hdr + 2 * ph_in + txt]

    def put(col, row, im):
        ax = fig.add_axes([left + col * (cw + gap), fy(rows_top[row] + ph_in), cw, ph_in / Hin])
        ax.axis("off")
        if im is None:
            ax.add_patch(plt.Rectangle((0.06, 0.06), 0.88, 0.88, transform=ax.transAxes, fc="#f3f2ef",
                                       ec="#c9c7c1", lw=0.5, ls=(0, (2, 2))))
            ax.text(0.5, 0.5, "template not\nsaved in the\ncase-A run", transform=ax.transAxes, ha="center",
                    va="center", fontsize=5.2, color=fc.INK2)
            return ax
        ax.imshow(im, interpolation="lanczos")
        return ax

    ax = put(0, 0, photo)
    fig.text(left + cw / 2, fy(hdr - 0.07), "Input photo", ha="center", fontsize=6.8, color=fc.INK)
    fig.text(left + cw / 2, fy(hdr + 0.5 * ph_in + ph_in), "Top: method\n\nBottom: its\ndefault face\n(no person:\n"
             "same pose,\nexpression\nand camera)", ha="center", va="center", fontsize=5.6, color=fc.INK)
    fig.text(left + cw / 2, fy(hdr + 2 * ph_in + txt / 2), "Error vs MRI\n(median, mm)", ha="center", va="center",
             fontsize=5.6, color=fc.INK)
    fig.text(left + cw / 2, fy(rows_top[2] + ph_in / 2), "Method minus\ndefault face\n(signed)",
             ha="center", va="center", fontsize=5.6, color=fc.INK)

    for k, ((lab, top, bot, diff), (em, et, h)) in enumerate(zip(panels, stats)):
        col = k + 1
        xc = left + col * (cw + gap) + cw / 2
        fig.text(xc, fy(hdr - 0.07), lab, ha="center", fontsize=6.8, fontweight="bold", color=fc.INK)
        put(col, 0, top)
        put(col, 1, bot)
        lo, hi = h["ci95"]
        lines = [f"Method {em:.2f}", f"Default {et:.2f}", f"Δ {h['median_diff_mm']:+.2f}",
                 f"[{lo:+.2f}, {hi:+.2f}]"]
        lines = [x.replace("-", "−") for x in lines]
        for i, s in enumerate(lines):
            fig.text(xc, fy(hdr + 2 * ph_in + 0.075 + i * 0.085), s, ha="center", va="center",
                     fontsize=5.6 if i < 3 else 5.0, color=fc.INK if i == 2 else fc.INK2,
                     fontweight="bold" if i == 2 else "normal")
        if diff is not None:
            put(col, 2, diff)
        else:
            a = put(col, 2, None)
            a.texts[0].set_text("No default\nface")

    cax = fig.add_axes([0.35, fy(Hin - 0.34), 0.3, 0.05 / Hin])
    cb = fig.colorbar(ScalarMappable(Normalize(-VLIM, VLIM), fc.CMAP), cax=cax, orientation="horizontal",
                      ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    cb.set_label("Method minus default face (mm); red: method surface outside its default face", fontsize=5.6,
                 labelpad=1.5)
    caption = (
        "Renders: the participant, photo 1; every surface is aligned to the participant's MRI skin, each template "
        "independently, as in the benchmark. UIKA's template is in its neutral canonical pose.\n"
        "Numbers: benchmark, 7 scans, median error against MRI in mm; \u0394 = method minus template, paired median "
        "[95% CI]. Map: 12 mm Gaussian smoothing, face area.\n"
        "FLAME eyeballs are removed in every render except LAM's template, which keeps them (render and numbers). "
        "The UIKA and FlexAvatar template numbers include eyeballs; their renders do not.")
    del caption  # the notes go to the figure caption in the paper text
    out = args.out
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
