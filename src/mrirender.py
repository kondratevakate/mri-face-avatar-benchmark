"""Geometry core for the MRI-render benchmark: T1 -> outer head mesh (RAS mm), pinhole camera, numba z-buffer
rasterizer with Lambert shading, back-projection, head frame from facial landmarks, camera grid.

Conventions
- World = scanner RAS in mm (+x subject right, +y anterior, +z superior).
- Head frame H: origin at the face centre (midpoint of eye centre and mouth centre), x_H toward the subject's LEFT
  (image right in a frontal photo), y_H up, z_H out of the face. Right-handed.
- Camera = OpenCV: x right, y down, z forward. p_cam = R @ p_world + t; u = f x / z + c, v = f y / z + c.
Runs in identity-ladder-metric/external/registration-env (nibabel, skimage, numba).
"""
import numpy as np
from numba import njit

# ---------------------------------------------------------------- MRI -> head mesh


def remove_compact_protrusions(m, vox, r_mm=7.0, max_extent_mm=16.0, min_ratio=0.6, min_fill=0.5,
                               vol_mm3=(100.0, 2500.0)):
    """Remove small, roughly isotropic blobs stuck to the head surface (skin fiducials such as vitamin-E capsules).

    Candidates are the parts of the mask that a ball of radius r_mm cannot reach (mask minus its opening). Only
    blobs that are compact are removed (r_mm must exceed the marker radius, else the ball fits inside it; 6-8 mm
    removed the same single blob on SIMON row 99): volume inside vol_mm3, largest extent <= max_extent_mm and smallest /
    largest extent >= min_ratio, and solid: volume >= min_fill of the ellipsoid inscribed in its bounding box (a
    capsule fills ~0.7; thin curved slivers of ear rims or lips cut off by the ball fill < 0.3). Ears are flat plates and the nose is elongated, so both fail the ratio test and
    stay. Where a blob is removed the surface underneath is the opened surface, so no hole is left.
    Returns the cleaned mask and a list of removed blobs (volume mm3, extents mm), for the scan's QC record."""
    from scipy import ndimage as ndi
    vox = np.asarray(vox, float)
    # opening by a ball via two Euclidean distance transforms (exact, and fast at 0.5 mm where a 29^3 structuring
    # element would be prohibitive): erode = inside points deeper than r, dilate back = points within r of those
    eroded = ndi.distance_transform_edt(m, sampling=vox) > r_mm
    opened = ndi.distance_transform_edt(~eroded, sampling=vox) <= r_mm
    res = m & ~opened
    lab, n = ndi.label(res)
    out, removed = m.copy(), []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        blob = lab[sl] == k
        vol = blob.sum() * vox.prod()
        idx = np.argwhere(blob)
        ext = (np.ptp(idx, 0) + 1) * vox
        fill = vol / (np.pi / 6.0 * ext.prod())
        if (vol_mm3[0] <= vol <= vol_mm3[1] and ext.max() <= max_extent_mm and ext.min() / ext.max() >= min_ratio
                and fill >= min_fill):
            out[sl][blob] = False
            removed.append({"volume_mm3": float(vol), "extent_mm": [float(e) for e in ext], "fill": float(fill)})
    return out, removed


MESH_CONFIGS = {
    # Every step that moves or smooths the surface, in mm, per source. No defaults: a scan is meshed only with a
    # named config, and the config is written to the scan's meta.json.
    #   input: "t1" = continuous intensity, threshold at rel_thr * p99 after a Gaussian of intensity_sigma_mm;
    #          "binary" = an existing head mask (label volume != background), no intensity smoothing or threshold
    #          (smoothing a binary mask before a 0.15 threshold would grow it by ~1 sigma).
    #   closing_mm: morphological closing (bridges thin gaps in the skin signal).
    #   mask_sigma_mm: Gaussian on the binary mask before marching cubes at 0.5 (unbiased on flat skin; removes
    #          voxel steps). 1 mm on 1 mm T1 equals the earlier 1-voxel setting; 1.5 mm removes the slice terracing of
    #          the manually segmented 0.5 mm MIDA labels (visual check 2026-11-06; moves the face skin by a median
    #          0.04-0.05 mm against 1 mm).
    #   resample_mm: None = mesh on the native grid; a number = resample the intensities linearly to this isotropic
    #          voxel first (thick-slice clinical T1, e.g. 6 mm sagittal: interpolates the skin between slices instead
    #          of leaving 6 mm terraces; the surface between slices is an interpolation, not a measurement).
    #   bg_percentile: None = intensities used as stored; a number = this percentile of the volume is subtracted
    #          first (clipped at 0). For volumes stored with a constant background offset (SIMON ses-029 T1Cube:
    #          air at about 272, tissue a few units above), where rel_thr * p99 lies below the air level and the
    #          mask would be the whole field of view.
    "t1_v1": {"input": "t1", "rel_thr": 0.15, "intensity_sigma_mm": 0.7, "closing_mm": 2.0, "mask_sigma_mm": 1.0,
                  "remove_markers": True, "resample_mm": None, "bg_percentile": None, "fill_axial_2d": False},
    "t1_bgsub_v1": {"input": "t1", "rel_thr": 0.15, "intensity_sigma_mm": 0.7, "closing_mm": 2.0,
                    "mask_sigma_mm": 1.0, "remove_markers": True, "resample_mm": None, "bg_percentile": 1.0,
                    "fill_axial_2d": False},
    "labels_mida_v1": {"input": "binary", "rel_thr": None, "intensity_sigma_mm": None, "closing_mm": 1.0,
                       "mask_sigma_mm": 1.5, "remove_markers": True, "resample_mm": None, "bg_percentile": None,
                       "fill_axial_2d": False},
    #   fill_axial_2d: True = after the 3D cavity filling, also fill holes in every axial slice. At a high threshold
    #          (0.20 x p99 on SIMON) the dark layer under the scalp falls below it, the mask becomes a hollow shell open
    #          at the neck, and the 3D filling leaves an inner surface under the forehead (QC 2026-11-23).
    #   thick_axis_sigma_mm: (resampled configs only) extra Gaussian on the mask along the original slice axis,
    #          added in quadrature to mask_sigma_mm; flattens the slice terraces, blurs shape across slices.
    #          rel_thr 0.10: at 0.15 the T1 SE 2022 lips broke into holes (visual check 2026-11-09).
    "t1_thick_iso1_v1": {"input": "t1", "rel_thr": 0.10, "intensity_sigma_mm": 0.7, "closing_mm": 2.0,
                         "mask_sigma_mm": 1.0, "remove_markers": True, "resample_mm": 1.0,
                         "thick_axis_sigma_mm": 2.5, "bg_percentile": None, "fill_axial_2d": False},
}


def resample_iso(d, affine, mm):
    """Linear resampling of a volume to an isotropic grid of `mm`; corners kept (scipy zoom grid), affine updated."""
    from scipy import ndimage as ndi
    vox = np.sqrt((affine[:3, :3] ** 2).sum(0))
    n_old = np.array(d.shape[:3])
    n_new = np.maximum(np.round((n_old - 1) * vox / mm).astype(int) + 1, 2)
    r = ndi.zoom(d, (n_new - 1) / (n_old - 1), order=1, grid_mode=False)
    A = affine.copy()
    A[:3, :3] = affine[:3, :3] @ np.diag((n_old - 1) / (np.array(r.shape) - 1))
    return r, A


def head_mesh(t1_path, config, qc=None):
    """Outer head surface of a volume in RAS mm, built with MESH_CONFIGS[config] (required): mask (threshold or
    binary input), closing, largest component, cavity filling, compact skin-marker removal, Gaussian on the mask and
    marching cubes at 0.5. Returns verts (n x 3, float64), faces. If qc is a dict, the config and the removed blobs
    are stored in it."""
    import nibabel as nib
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes

    cfg = MESH_CONFIGS[config]  # KeyError on an unknown name is intended
    img = nib.load(t1_path)
    vox = np.sqrt((img.affine[:3, :3] ** 2).sum(0))
    d = np.asarray(img.dataobj, dtype=np.float32)
    if d.ndim == 4:
        d = d[..., 0]
    A = img.affine
    if cfg["resample_mm"] is not None:
        thick = int(np.argmax(vox))  # the slice axis of a thick-slice acquisition
        d, A = resample_iso(d, A, cfg["resample_mm"])
        vox = np.sqrt((A[:3, :3] ** 2).sum(0))
    if cfg["bg_percentile"] is not None:  # KeyError on a config without the key is intended
        d = np.clip(d - np.percentile(d, cfg["bg_percentile"]), 0, None)
    if cfg["input"] == "t1":
        d = ndi.gaussian_filter(d, cfg["intensity_sigma_mm"] / vox)
        m = d > cfg["rel_thr"] * np.percentile(d, 99)
    elif cfg["input"] == "binary":
        m = d > 0
    else:
        raise ValueError(f"unknown input kind {cfg['input']!r}")
    it = max(int(round(cfg["closing_mm"] / vox.min())), 1)
    m = ndi.binary_closing(m, iterations=it)
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("empty head mask")
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_fill_holes(m)
    if cfg["fill_axial_2d"]:  # KeyError on a config without the key is intended
        ax = int(np.argmax(np.abs(A[2, :3])))  # voxel axis closest to superior
        for k in range(m.shape[ax]):
            sl = [slice(None)] * 3
            sl[ax] = k
            m[tuple(sl)] = ndi.binary_fill_holes(m[tuple(sl)])
    removed = []
    if cfg["remove_markers"]:
        m, removed = remove_compact_protrusions(m, vox)
        lab, _ = ndi.label(m)
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    if qc is not None:
        qc["mesh_config"] = {"name": config, **cfg, "closing_iterations": it, "voxel_mm": [float(x) for x in vox]}
        qc["removed_markers"] = removed
    sig = np.full(3, float(cfg["mask_sigma_mm"]))
    if cfg["resample_mm"] is not None:  # extra smoothing across the original thick slices only (terraces)
        sig[thick] = float(np.hypot(cfg["mask_sigma_mm"], cfg["thick_axis_sigma_mm"]))
    s = ndi.gaussian_filter(m.astype(np.float32), sig / vox)
    s = np.pad(s, 1)  # close the surface where the head touches the field of view
    v, f, _, _ = marching_cubes(s, 0.5)
    v -= 1
    v = v @ A[:3, :3].T + A[:3, 3]
    f = orient_outward(v, f)
    return v.astype(np.float64), f.astype(np.int32)


def signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def orient_outward(v, f):
    """Flip the winding if the closed surface has negative signed volume, so normals point out of the head."""
    return f[:, ::-1].copy() if signed_volume(v, f) < 0 else f


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- camera


def look_at(cam_pos, target, up):
    """World->camera rotation R (rows = camera axes in world) and translation t for an OpenCV camera."""
    z = np.asarray(target, float) - np.asarray(cam_pos, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ np.asarray(cam_pos, float)


def project(p, R, t, f, c):
    q = p @ R.T + t
    return np.c_[f * q[:, 0] / q[:, 2] + c[0], f * q[:, 1] / q[:, 2] + c[1], q[:, 2]]


def backproject(uv, z, R, t, f, c):
    """Pixel (u, v) at camera depth z -> world points."""
    uv, z = np.atleast_2d(uv), np.atleast_1d(z)
    q = np.c_[(uv[:, 0] - c[0]) * z / f, (uv[:, 1] - c[1]) * z / f, z]
    return (q - t) @ R


def f_px(f_mm_equiv, size):
    """Focal length in pixels for a 35 mm-equivalent focal length on a square sensor 36 mm wide."""
    return f_mm_equiv / 36.0 * size


# ---------------------------------------------------------------- rasterizer


@njit(cache=True)
def _raster(uvz, f, size):
    depth = np.full((size, size), np.inf)
    tri = np.full((size, size), -1, np.int64)
    bary = np.zeros((size, size, 3))
    for k in range(f.shape[0]):
        a, b, c = f[k, 0], f[k, 1], f[k, 2]
        x0, y0, z0 = uvz[a, 0], uvz[a, 1], uvz[a, 2]
        x1, y1, z1 = uvz[b, 0], uvz[b, 1], uvz[b, 2]
        x2, y2, z2 = uvz[c, 0], uvz[c, 1], uvz[c, 2]
        if z0 <= 0 or z1 <= 0 or z2 <= 0:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xmin = max(int(np.floor(min(x0, x1, x2))), 0)
        xmax = min(int(np.ceil(max(x0, x1, x2))), size - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0)
        ymax = min(int(np.ceil(max(y0, y1, y2))), size - 1)
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                X, Y = px + 0.5, py + 0.5
                w0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) / area
                w1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) / area
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                zi = 1.0 / (w0 / z0 + w1 / z1 + w2 / z2)  # perspective-correct depth
                if zi < depth[py, px]:
                    depth[py, px] = zi
                    tri[py, px] = k
                    bary[py, px, 0] = w0
                    bary[py, px, 1] = w1
                    bary[py, px, 2] = w2
    return depth, tri, bary


def render(v, faces, normals, R, t, f, size, albedo=0.72, ambient=0.22, bg=110):
    """Grey Lambert render, key light at the camera plus a weak light from above. Returns uint8 RGB image, camera
    depth (inf = background), triangle id per pixel (-1 = background) and the visible-vertex mask."""
    c = ((size) / 2.0, (size) / 2.0)
    uvz = project(v, R, t, f, c)
    depth, tri, bary = _raster(uvz, faces, size)
    hit = tri >= 0
    n_cam = normals @ R.T
    fid = tri[hit]
    nb = (n_cam[faces[fid, 0]] * bary[hit, 0:1] + n_cam[faces[fid, 1]] * bary[hit, 1:2]
          + n_cam[faces[fid, 2]] * bary[hit, 2:3])
    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
    key = np.clip(-nb[:, 2], 0, 1)  # light travels along +z_cam
    top = np.clip(-nb[:, 1], 0, 1)  # from above (camera -y)
    shade = albedo * (0.8 * key + 0.25 * top) + ambient
    img = np.full((size, size), float(bg))
    img[hit] = np.clip(shade, 0, 1) * 255
    visible = vertex_visibility(uvz, n_cam, v @ R.T + t, depth, f)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.uint8)
    return rgb, depth, tri, visible


def vertex_visibility(uvz, n_cam, p_cam, depth, f, tol=1.0, k_px=3.0):
    """A vertex is seen when it projects inside the image, faces the camera and is not behind the depth buffer
    (minimum over its 3 x 3 pixel neighbourhood, so sub-pixel triangles still count) by more than
    tol + k_px pixel footprints (z / f mm each): on a sloped surface the neighbourhood minimum sits below the
    vertex by about one footprint per unit slope."""
    size = depth.shape[0]
    u = np.floor(uvz[:, 0]).astype(int)
    w = np.floor(uvz[:, 1]).astype(int)
    inside = (u >= 1) & (u < size - 1) & (w >= 1) & (w < size - 1) & (uvz[:, 2] > 0)
    dmin = np.full(len(u), np.inf)
    ui, wi = u[inside], w[inside]
    loc = np.full(ui.shape, np.inf)
    for du in (-1, 0, 1):
        for dw in (-1, 0, 1):
            loc = np.minimum(loc, depth[wi + dw, ui + du])
    dmin[inside] = loc
    facing = np.einsum("ij,ij->i", n_cam, p_cam) < 0
    return inside & facing & (uvz[:, 2] <= dmin + tol + k_px * uvz[:, 2] / f)


# ---------------------------------------------------------------- head frame

EYE_R_IDX = [33, 133, 159, 145]   # subject's right eye (MediaPipe face mesh)
EYE_L_IDX = [362, 263, 386, 374]  # subject's left eye
MOUTH_IDX = [61, 291, 13, 14]
NOSE_TIP, CHIN = 1, 152


def head_frame(L3):
    """Head frame from 3D MediaPipe landmarks (478 x 3, world). Returns origin o and rotation H (rows = x_H, y_H,
    z_H in world) so that p_H = H @ (p - o)."""
    er, el = L3[EYE_R_IDX].mean(0), L3[EYE_L_IDX].mean(0)
    mouth = L3[MOUTH_IDX].mean(0)
    eye_mid = 0.5 * (er + el)
    x = el - er
    x /= np.linalg.norm(x)
    y = eye_mid - mouth
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if (L3[NOSE_TIP] - eye_mid) @ z < 0:  # nose must point out of the face
        raise ValueError("head frame: nose behind the eye plane; landmarks inconsistent")
    return 0.5 * (eye_mid + mouth), np.stack([x, y, z])


def camera_on_sphere(yaw_deg, pitch_deg, dist):
    """Camera centre in the head frame for a head turned by yaw (positive = camera toward the subject's left) and
    pitch (positive = camera above), looking at the origin."""
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    return dist * np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])


def camera_in_world(o, H, yaw, pitch, dist):
    pos = o + H.T @ camera_on_sphere(yaw, pitch, dist)
    return look_at(pos, o, H[1])
