"""Within-person facial change across SIMON sessions, measured by MRI (the ground truth avatars must recover).

Two rigid bodies (decision 2026-11-06, the PI): the skull and the mandible move independently, so mouth opening and
jaw protrusion would otherwise dominate the lower face (pilot: chin +-5.5 mm against <1 mm upper-face change).
1. Cranium: each session's T1 is aligned RIGIDLY to the reference by the cranium only (head mask eroded by
   CRANIUM_ERODE_MM, above the eye level of the reference head frame).
2. Jaw: a second rigid registration, initialised from the cranium transform, on the mandible region: head interior
   deeper than JAW_ERODE_MM (excludes the skin and subcutaneous fat whose change we measure) inside an ellipsoid
   around the mandible body (JAW_ELLIPSOID, reference head frame). The relative jaw pose (rotation angle, chin
   shift) is recorded per session; implausible poses are flagged and fall back to cranium-only.
The session's skin surface (mesh config MESH_CONFIG) is mapped into the reference frame with each transform; for
every reference face vertex the signed distance along the reference normal is taken for both and blended with a
smooth weight w(y) (sigmoid, centre JAW_BLEND_Y_MM, scale JAW_BLEND_MM), so there is no seam:
  delta = (1 - w) * delta_cranium + w * delta_jaw     (+ = session skin further out).
Lips sit in the blend zone and move on their own: treat them as a mobile region (own test-retest floor).
Per-region medians use fixed boxes in the reference head frame (x to the subject's left, y up, z out of the face,
origin between eye centre and mouth centre). Scalp regions (vertex, occiput) are reported as an alignment check:
skull does not change, so their residual is the floor of this measurement.

Usage (registration-env): python ageing_delta.py OUT_DIR REF_MESH_DIR ROW [ROW ...]   (rows of simon_qc.csv)
       or:                  python ageing_delta.py OUT_DIR REF_MESH_DIR --list SESSIONS_CSV
Either form takes --cranium-model affine (amendment A1, standard part): the cranium fit continues from the rigid
result as a 12-parameter affine MI fit, and the skin delta uses it; the jaw body stays rigid. Every record names the
cranium_model it used (rigid when the flag is absent, as in all runs before 2026-11-09).
SESSIONS_CSV (any person, e.g. MyConnectome) has columns label, t1 (path), epoch (free text, e.g. a year; may be
empty), model; the reference session is the row whose t1 file name equals REF_MESH_DIR/meta.json "t1".
Writes OUT_DIR/delta_<row>.npz (delta = blended, delta_cranium = skull-only, w) and OUT_DIR/ageing_delta.json.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mrirender as mr  # noqa: E402

MESH_CONFIG = "t1_v1"
REF_ROW = 99  # SIMON row 99 (ses-073, age 46.4): best-QC session, already rendered
CRANIUM_ERODE_MM = 12.0
JAW_ERODE_MM = 10.0           # chin soft tissue is ~10-12 mm: keep it out of the jaw registration
JAW_ELLIPSOID = dict(c=(0.0, -65.0, -55.0), r=(55.0, 25.0, 50.0))  # mandible body, reference head frame (mm)
JAW_BLEND_Y_MM, JAW_BLEND_MM = -40.0, 5.0  # w = 0.5 just below the lower lip; 0.98 at the chin, 0.12 at the mouth
JAW_MAX_ROT_DEG, JAW_MAX_SHIFT_MM = 20.0, 15.0  # beyond this the jaw registration is treated as failed
DATA = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")  # VM: export DATA_ROOT to the mirrored data tree
QC_CSV = os.path.join(DATA, "projects", "mri-face-avatar-benchmark", "session-qc-20261105", "simon_qc.csv")
BIDS = os.path.join(DATA, "brain_images", "SIMON_data", "SIMON_BIDS", "sub-032633")
RAS2LPS = np.diag([-1.0, -1.0, 1.0])

# boxes in the reference head frame (mm): name -> (x range on |x| or signed, y range, z min)
REGIONS = {
    "forehead": dict(ax=(0, 45), y=(40, 80), z=-15),
    "temples": dict(ax=(45, 75), y=(15, 60), z=-40),
    "periorbital": dict(ax=(15, 50), y=(15, 40), z=-5),
    "nose": dict(ax=(0, 15), y=(-10, 40), z=5),
    "cheeks": dict(ax=(25, 65), y=(-35, 12), z=-35),
    "lips": dict(ax=(0, 25), y=(-45, -15), z=-5),
    "chin": dict(ax=(0, 30), y=(-90, -50), z=-25),
}
SCALP = {"vertex": lambda h: h[:, 1] > 110, "occiput": lambda h: (h[:, 2] < -150) & (h[:, 1] > 20)}


def to_head(v, o, H):
    """World (RAS) -> reference head frame. H rows are the head axes (render_grid: v_head = (v - o) @ H.T)."""
    return (np.asarray(v, float) - o) @ np.asarray(H).T


def from_head(h, o, H):
    return np.asarray(h, float) @ np.asarray(H) + o


def read_session_list(path):
    """Rows of a SESSIONS_CSV as dicts with label, t1, epoch, model; every t1 must exist."""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    missing = [r["label"] for r in rows if not os.path.isfile(r["t1"])]
    if missing:
        raise FileNotFoundError(f"t1 missing for {missing}")
    return rows


def t1_path(row):
    r = next(x for x in csv.DictReader(open(QC_CSV)) if x["row"] == str(row))
    ses = f"ses-{int(r['session']):03d}"
    return simon_t1(BIDS, ses, r["run"]), r


def simon_t1(bids, ses, run):
    """The run-N T1w of a SIMON session. Some sessions carry an acq- label (ses-032: acq-10iso run-1,
    acq-08iso run-2), so match `*run-N_T1w` and require exactly one file."""
    hits = sorted(glob.glob(os.path.join(bids, ses, "anat", f"sub-032633_{ses}_*run-{run}_T1w.nii.gz")))  # * may be empty
    if len(hits) != 1:
        raise FileNotFoundError(f"{ses} run-{run}: expected one T1w, found {len(hits)}")
    return hits[0]


def region_masks(h):
    out = {}
    for k, b in REGIONS.items():
        ax = np.abs(h[:, 0])
        out[k] = (ax >= b["ax"][0]) & (ax < b["ax"][1]) & (h[:, 1] >= b["y"][0]) & (h[:, 1] < b["y"][1]) & (h[:, 2] > b["z"])
    return out


def _deep_voxels(ref_img, o, H, erode_mm):
    """Voxels of the reference head interior deeper than erode_mm, with their reference head-frame coordinates."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    a = sitk.GetArrayFromImage(ref_img).astype(np.float32)  # z, y, x
    head = ndi.gaussian_filter(a, 1) > 0.15 * np.percentile(a, 99)
    head = ndi.binary_fill_holes(head)
    sp = np.array(ref_img.GetSpacing())[::-1]
    deep = ndi.distance_transform_edt(head, sampling=sp) > erode_mm
    zz, yy, xx = np.nonzero(deep)
    idx = np.c_[xx, yy, zz].astype(float)  # SimpleITK index order (x, y, z)
    D = np.array(ref_img.GetDirection()).reshape(3, 3)
    lps = np.array(ref_img.GetOrigin()) + idx * np.array(ref_img.GetSpacing()) @ D.T
    return deep.shape, (zz, yy, xx), to_head(lps @ RAS2LPS, o, H)


def _mask_image(ref_img, shape, zyx, keep):
    import SimpleITK as sitk
    m = np.zeros(shape, np.uint8)
    m[zyx[0][keep], zyx[1][keep], zyx[2][keep]] = 1
    mask = sitk.GetImageFromArray(m)
    mask.CopyInformation(ref_img)
    return mask


def cranium_mask(ref_img, o, H):
    """SimpleITK mask on the reference grid: head interior deeper than CRANIUM_ERODE_MM, above eye level."""
    shape, zyx, h = _deep_voxels(ref_img, o, H, CRANIUM_ERODE_MM)
    return _mask_image(ref_img, shape, zyx, h[:, 1] > 30.0)  # eye level of the eye-mouth origin frame ~ +30 mm


def in_jaw_ellipsoid(h):
    c, r = np.array(JAW_ELLIPSOID["c"]), np.array(JAW_ELLIPSOID["r"])
    return (((h - c) / r) ** 2).sum(1) <= 1.0


def jaw_mask(ref_img, o, H):
    """SimpleITK mask: head interior deeper than JAW_ERODE_MM inside the mandible ellipsoid (anatomical, no box)."""
    shape, zyx, h = _deep_voxels(ref_img, o, H, JAW_ERODE_MM)
    keep = in_jaw_ellipsoid(h)
    if keep.sum() < 1000:
        raise ValueError(f"jaw mask has only {int(keep.sum())} voxels")
    return _mask_image(ref_img, shape, zyx, keep)


def jaw_weight(h):
    """Smooth cranium->jaw blend weight per reference vertex (0 above the mouth, 1 at the chin)."""
    return 1.0 / (1.0 + np.exp((h[:, 1] - JAW_BLEND_Y_MM) / JAW_BLEND_MM))


def relative_pose(Rc, pc, Rj, pj):
    """Jaw pose relative to the cranium: rotation angle (deg) of Rj Rc^T and the shift of a reference point."""
    Rrel = np.asarray(Rj) @ np.asarray(Rc).T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))))
    return ang, np.asarray(pj, float) - np.asarray(pc, float)


def blend(d_c, d_j, w):
    """Blend per-vertex deltas; where one side is undefined only the other is used, and only if it dominates."""
    out = (1 - w) * d_c + w * d_j
    out = np.where(np.isnan(d_j) & (w < 0.02), d_c, out)
    out = np.where(np.isnan(d_c) & (w > 0.98), d_j, out)
    return out


SCALP_FAIL_MM = 2.0  # skull does not change: a larger scalp residual means the alignment failed (row 4, 2026-11-06)
FRONT_Z_MM = -40.0   # change is computed on every reference vertex in front of this plane (continuous map)


def head_shape(img):
    """Binary head mask (float image) for a contrast-independent start: the same threshold rule as the masks."""
    import SimpleITK as sitk
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    from scipy import ndimage as ndi
    m = ndi.binary_fill_holes(ndi.gaussian_filter(a, 1) > 0.15 * np.percentile(a, 99)).astype(np.float32)
    out = sitk.GetImageFromArray(m)
    out.CopyInformation(img)
    return out


def register(ref_img, mov_img, mask):
    """Rigid MI registration from three starts; the lower metric wins:
    image moments, image geometry (row 4: a moments start alone fell into a 29 mm false optimum on a truncated
    FOV), and the moments of the binary head shapes (contrast-independent: MyConnectome GE sessions, 2026-11-07).
    A start that raises (e.g. MI 'too many samples outside the moving image' on a small FOV) is skipped and
    recorded; only if every start fails does the session fail."""
    import SimpleITK as sitk
    f, m = sitk.Cast(ref_img, sitk.sitkFloat32), sitk.Cast(mov_img, sitk.sitkFloat32)
    M = sitk.CenteredTransformInitializerFilter
    starts = [("moments", lambda: sitk.CenteredTransformInitializer(f, m, sitk.Euler3DTransform(), M.MOMENTS)),
              ("geometry", lambda: sitk.CenteredTransformInitializer(f, m, sitk.Euler3DTransform(), M.GEOMETRY)),
              ("head_shape", lambda: sitk.CenteredTransformInitializer(head_shape(f), head_shape(m),
                                                                        sitk.Euler3DTransform(), M.MOMENTS))]
    best, errors = None, {}
    for name, make in starts:
        try:
            T, metric = _register_from(f, m, mask, make())
        except RuntimeError as e:
            errors[name] = str(e)[:120]
            continue
        if best is None or metric < best[1]:
            best = (T, metric, name)
    if best is None:
        raise RuntimeError(f"all registration starts failed: {errors}")
    register.last = {"start": best[2], "failed_starts": sorted(errors)}
    return best[0], best[1]


def cranium_scale(ref_img, mov_img, mask, T):
    """Diagnostic: isotropic scale of a similarity fit on the cranium, started from the rigid result. An adult
    skull does not grow, so scale != 1 is scanner calibration (gradient scaling / voxel size), not ageing."""
    import SimpleITK as sitk
    f, m = sitk.Cast(ref_img, sitk.sitkFloat32), sitk.Cast(mov_img, sitk.sitkFloat32)
    init = sitk.Similarity3DTransform()
    init.SetCenter(T.GetCenter())
    init.SetMatrix(T.GetMatrix())
    init.SetTranslation(T.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    while hasattr(out, "GetNumberOfTransforms"):
        out = out.GetNthTransform(0)
    return float(sitk.Similarity3DTransform(out).GetScale())


def cranium_affine(ref_img, mov_img, mask, T):
    """Amendment A1, standard part (2026-11-09): full affine MI fit on the cranium, started from the rigid result,
    same mask, metric and optimiser as cranium_scale. 12 parameters absorb a global scanner scaling/shear (gradient
    calibration); the face is never in the fit set. Returns a SimpleITK AffineTransform (fixed -> moving)."""
    import SimpleITK as sitk
    f, m = sitk.Cast(ref_img, sitk.sitkFloat32), sitk.Cast(mov_img, sitk.sitkFloat32)
    init = sitk.AffineTransform(3)
    init.SetCenter(T.GetCenter())
    init.SetMatrix(T.GetMatrix())
    init.SetTranslation(T.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    while hasattr(out, "GetNumberOfTransforms"):
        out = out.GetNthTransform(0)
    return sitk.AffineTransform(out), float(R.GetMetricValue())


def affine_summary(A):
    """Singular values (scale per principal axis) and shear-free rotation angle of an affine matrix."""
    M = np.reshape(A, (3, 3))
    U, s, Vt = np.linalg.svd(M)
    Rm = U @ Vt
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
    return {"scales": [float(x) for x in s], "rot_deg": ang}


CRANIUM_MODELS = ("rigid", "affine")


def pop_cranium_model(argv):
    """--cranium-model rigid|affine (A1). Written into every record, so each output names the model it used."""
    if "--cranium-model" not in argv:
        return argv, "rigid"
    i = argv.index("--cranium-model")
    model = argv[i + 1] if i + 1 < len(argv) else ""
    if model not in CRANIUM_MODELS:
        raise ValueError(f"--cranium-model must be one of {CRANIUM_MODELS}, got {model!r}")
    return argv[:i] + argv[i + 2:], model


def alignment_failed(scalp_res):
    """True if any scalp residual exceeds SCALP_FAIL_MM or is NaN (no scalp point within 15 mm: the alignment is off).
    max() over a dict with a NaN first returns NaN and NaN > x is False, which let row 4 pass on 2026-11-24."""
    v = np.array(list(scalp_res.values()), float)
    return bool((~np.isfinite(v)).any() or (v > SCALP_FAIL_MM).any())


def pop_mesh_config(argv):
    """--mesh-config NAME: skin extraction config for the SIMON row form (skin-shift sensitivity, 2026-11-23).
    Absent = MESH_CONFIG, as in every run before 2026-11-23. The name must already be registered in
    mrirender.MESH_CONFIGS (src/skin_shift.py registers its variants on import); an unknown name raises."""
    if "--mesh-config" not in argv:
        return argv, None
    i = argv.index("--mesh-config")
    name = argv[i + 1] if i + 1 < len(argv) else ""
    if name not in mr.MESH_CONFIGS:
        raise ValueError(f"--mesh-config {name!r} is not a registered mesh config")
    return argv[:i] + argv[i + 2:], name


EDGE_MM = 3.0  # session surface points closer than this to the volume edge are a cut, not skin (nose-cut FOVs)


def fov_edge_distance_mm(img, pts_lps):
    """Distance (mm) of LPS points to the nearest face of the image volume; negative = outside."""
    D = np.array(img.GetDirection()).reshape(3, 3)
    sp, org, size = np.array(img.GetSpacing()), np.array(img.GetOrigin()), np.array(img.GetSize())
    idx = (np.linalg.solve(D, (np.asarray(pts_lps, float) - org).T).T) / sp  # continuous index
    lo, hi = idx * sp, (size - 1 - idx) * sp
    return np.minimum(lo, hi).min(1)


def recenter(T, c_new):
    """Same mapping, rotation centre moved to c_new: R(x-c0)+c0+t0 = R(x-c1)+c1+t1 with t1 = R(c1-c0)+c0+t0-c1."""
    import SimpleITK as sitk
    R = np.reshape(T.GetMatrix(), (3, 3))
    c0, t0, c1 = np.array(T.GetCenter()), np.array(T.GetTranslation()), np.asarray(c_new, float)
    out = sitk.Euler3DTransform()
    out.SetCenter(tuple(c1))
    out.SetMatrix(tuple(R.ravel()))
    out.SetTranslation(tuple(R @ (c1 - c0) + c0 + t0 - c1))
    return out


def register_jaw(ref_img, mov_img, mask, T_cranium, center_lps):
    """Rigid MI registration of the mandible region, started from the cranium transform with the rotation centre
    moved to the mandible (a rotation about the skull centre swings the chin far: pilot row 1, 7.6 deg = 19 mm).
    Small steps and no coarse level: the jaw sits within a few mm / degrees of the cranium pose."""
    import SimpleITK as sitk
    f, m = sitk.Cast(ref_img, sitk.sitkFloat32), sitk.Cast(mov_img, sitk.sitkFloat32)
    init = recenter(T_cranium, center_lps)
    return _register_from(f, m, mask, init, step=0.5, shrink=(2, 1), smooth=(1, 0))


def as_euler(T):
    """ImageRegistrationMethod.Execute returns a CompositeTransform wrapping the optimised Euler3DTransform; unwrap
    it so the matrix and parameters are available (jaw pose, jaw initialisation)."""
    import SimpleITK as sitk
    while hasattr(T, "GetNumberOfTransforms"):
        if T.GetNumberOfTransforms() != 1:
            raise ValueError(f"expected one transform in the composite, got {T.GetNumberOfTransforms()}")
        T = T.GetNthTransform(0)
    return sitk.Euler3DTransform(T)


def _register_from(f, m, mask, init, step=2.0, shrink=(4, 2, 1), smooth=(2, 1, 0)):
    import SimpleITK as sitk
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(step, 1e-4, 300, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(list(shrink))
    R.SetSmoothingSigmasPerLevel(list(smooth))
    R.SetInitialTransform(init, inPlace=False)
    T = as_euler(R.Execute(f, m))
    return T, R.GetMetricValue()


def main():
    import SimpleITK as sitk
    from scipy.spatial import cKDTree
    sys.argv, cranium_model = pop_cranium_model(sys.argv)
    sys.argv, mesh_config = pop_mesh_config(sys.argv)
    out, ref_dir = sys.argv[1], sys.argv[2]
    if mesh_config and sys.argv[3:4] == ["--list"]:
        raise ValueError("--mesh-config applies to the SIMON row form; a session list names mesh_config per row")
    if sys.argv[3:4] == ["--list"]:
        sessions = [{"row": r["label"], "path": r["t1"], "age": None, "epoch": r.get("epoch", ""),
                     "model": r.get("model", ""), "field_T": "",
                     # thick-slice sessions name their own mesh config (e.g. t1_thick_iso1_v1); a list without the
                     # column (MyConnectome, SIMON) uses MESH_CONFIG; the config used is written per session
                     "mesh_config": r.get("mesh_config") or MESH_CONFIG} for r in read_session_list(sys.argv[4])]
    else:
        sessions = []
        for row in sys.argv[3:]:
            path, info = t1_path(row)
            sessions.append({"row": int(row), "path": path, "age": float(info["age"]), "epoch": "",
                             "model": info["model"], "field_T": info["field_T"],
                             "mesh_config": mesh_config or MESH_CONFIG})
    os.makedirs(out, exist_ok=True)
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    meta = json.load(open(os.path.join(ref_dir, "meta.json")))
    if mesh_config and meta.get("mesh_config") != mesh_config:
        # reference and sessions must share the skin extraction, or every delta carries the config offset
        raise ValueError(f"reference mesh was built with {meta.get('mesh_config')!r}, sessions with {mesh_config!r}")
    o, H = ref["o"], ref["H"]
    vr, fr = ref["v_world"].astype(np.float64), ref["faces"]
    nr = mr.vertex_normals(vr, fr)
    hr = to_head(vr, o, H)
    regs = region_masks(hr)
    front = hr[:, 2] > FRONT_Z_MM
    scalp = {k: f(hr) for k, f in SCALP.items()}
    if sys.argv[3:4] == ["--list"]:
        hits = [x["path"] for x in sessions if os.path.basename(x["path"]) == meta["t1"]]
        if len(hits) != 1:
            raise ValueError(f"reference t1 {meta['t1']} must appear exactly once in the session list")
        ref_t1 = hits[0]
    else:
        ref_t1 = t1_path(REF_ROW)[0]
        assert os.path.basename(ref_t1) == meta["t1"], "reference mesh was not built from the reference row"
    ref_img = sitk.ReadImage(ref_t1)
    mask = cranium_mask(ref_img, o, H)
    jmask = jaw_mask(ref_img, o, H)
    jaw_c_lps = tuple(from_head(JAW_ELLIPSOID["c"], o, H) @ RAS2LPS)  # mandible centre, reference LPS
    w = jaw_weight(hr).astype(np.float32)
    chin_pt = tuple(vr[regs["chin"]].mean(0) @ RAS2LPS)  # reference chin centroid, LPS
    summary = []
    for ses in sessions:
        row, path = ses["row"], ses["path"]
        rec = {k: ses[k] for k in ("row", "age", "epoch", "model", "field_T", "mesh_config")}
        rec["cranium_model"] = cranium_model
        try:
            mov_img = sitk.ReadImage(path)
            T, metric = register(ref_img, mov_img, mask)
            rec["registration"] = dict(register.last)
            T_rigid = T
            if cranium_model == "affine":
                # the skin delta uses the affine cranium; the jaw stays a rigid body started from the rigid fit
                T, metric = cranium_affine(ref_img, mov_img, mask, T_rigid)
                rec["affine"] = affine_summary(T.GetMatrix())
            vm, fm = mr.head_mesh(path, ses["mesh_config"])
            edge_ok = fov_edge_distance_mm(mov_img, vm @ RAS2LPS) >= EDGE_MM
            rec["fov_edge_excluded_frac"] = float(1 - edge_ok.mean())
            # moving RAS -> LPS -> fixed LPS (inverse of fixed->moving) -> RAS
            vm_lps = vm @ RAS2LPS
            sel = front | scalp["vertex"] | scalp["occiput"]

            def signed(Tx):
                Ti = Tx.GetInverse()
                vf = np.array([Ti.TransformPoint(tuple(p)) for p in vm_lps]) @ RAS2LPS
                _, j = cKDTree(vf).query(vr[sel], workers=-1)
                dd = np.full(len(vr), np.nan, np.float32)
                dd[sel] = np.einsum("ij,ij->i", nr[sel], vf[j] - vr[sel])
                dd[np.flatnonzero(sel)[~edge_ok[j]]] = np.nan  # matched to a cut at the volume edge: no skin
                dd[sel & (np.abs(dd) > 15)] = np.nan  # no correspondence (different coverage), never a filler value
                return dd

            d_c = signed(T)
            scalp_res = {k: float(np.nanmedian(np.abs(d_c[m]))) for k, m in scalp.items()}
            failed = alignment_failed(scalp_res)
            if not failed:
                try:
                    rec["cranium_scale"] = cranium_scale(ref_img, mov_img, mask, T_rigid)
                except RuntimeError as e:
                    rec["cranium_scale_error"] = str(e)[:120]
            jaw = {"status": "skipped_cranium_failed"}
            d = d_c
            if not failed:
                Tj, jmetric = register_jaw(ref_img, mov_img, jmask, T_rigid, jaw_c_lps)
                ang, shift = relative_pose(np.reshape(T_rigid.GetMatrix(), (3, 3)), T_rigid.TransformPoint(chin_pt),
                                           np.reshape(Tj.GetMatrix(), (3, 3)), Tj.TransformPoint(chin_pt))
                ok = ang <= JAW_MAX_ROT_DEG and float(np.linalg.norm(shift)) <= JAW_MAX_SHIFT_MM
                jaw = {"status": "ok" if ok else "jaw_registration_failed", "mi_metric": float(jmetric),
                       "rot_deg": ang, "chin_shift_mm": float(np.linalg.norm(shift))}
                if ok:
                    d = blend(d_c, signed(Tj), w).astype(np.float32)
            np.savez_compressed(os.path.join(out, f"delta_{row}.npz"), delta=d, delta_cranium=d_c, w=w)
            rec.update({"status": "registration_failed" if failed else "ok", "mi_metric": float(metric), "jaw": jaw,
                        "regions_median_mm": {k: float(np.nanmedian(d[m])) for k, m in regs.items()},
                        "regions_valid_frac": {k: float(np.isfinite(d[m]).mean()) for k, m in regs.items()},
                        "scalp_abs_median_mm": scalp_res})
        except Exception as e:  # noqa: BLE001 - per session, recorded
            rec.update({"status": f"error:{type(e).__name__}", "detail": str(e)[:200]})
        summary.append(rec)
        print(json.dumps({k: rec[k] for k in ("row", "age", "epoch", "model", "status")} |
                         ({"scalp": rec.get("scalp_abs_median_mm")} if "scalp_abs_median_mm" in rec else {}) |
                         ({"jaw": rec["jaw"]} if "jaw" in rec else {})), flush=True)
    json.dump(summary, open(os.path.join(out, "ageing_delta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
