"""Residual misalignment per tissue after the rigid cranium registration, as a function of position in the
session's scanner coordinates: a diagnostic for gradient nonlinearity (GNL).

Why: the ageing deltas (src/ageing_delta.py) align every SIMON session to the reference by one rigid transform on
the cranium. Gradient nonlinearity is a smooth spatial warp that grows away from the magnet isocentre and differs
by scanner; a rigid transform cannot absorb it. Motion or a registration error is rigid and can.

Method (reference = the ageing reference session, its head frame from REF_MESH_DIR):
1. Tissue classes on the reference only (skull strip by threshold + depth + opening, no external tool):
   brain (deep inside the brain mask), skull (dark shell of the vault between scalp and brain), face_bone (deep
   tissue of the mid face above the mouth: orbits, maxilla, zygoma, nose; the mandible is excluded because it
   moves on its own), face_skin (the facial skin surface, the tissue whose ageing is measured).
2. Patch centres on a regular grid in each class; each patch is a SPHERE (no box windows) of radius PATCH_R_MM.
3. Per session: the rigid cranium transform T of ageing_delta.register (imported, unchanged), then per patch a
   translation-only MI registration composed after T: the reference point p corresponds to T(p + u) in the
   session. u (reference LPS, mm) is the local residual that the rigid alignment left.
4. Every patch records p (reference LPS), x = T(p) (session world LPS: distance to world (0,0,0), which is the
   scanner reference point when the header is scanner-native; see scanner_inventory.py) and the session head
   centre, so residuals can be related to the isocentre distance and to the head-centre distance separately.

Usage: python gradnl_patches.py --config gp_v1 OUT_DIR REF_MESH_DIR ROW [ROW ...]   (rows of simon_qc.csv)
Writes OUT_DIR/patches_<row>.npz, OUT_DIR/tissue_ref.npz (class masks), OUT_DIR/gradnl.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

CONFIGS = {
    "gp_v1": dict(
        patch_r_mm=12.0,           # sphere radius of a patch
        grid_mm=14.0,              # spacing of patch centres per class
        max_per_class=90,
        head_rel_thr=0.15,         # head mask rule as mrirender/ageing_delta: smoothed T1 > 0.15 * p99
        brain_min_depth_mm=10.0,   # skull strip: candidate brain voxels deeper than this below the skin
        brain_rel_thr=0.30,        # ... and brighter than this * p99 (GM/WM; CSF and bone are darker)
        brain_open_mm=3.0,
        brain_core_mm=12.0,        # brain patch centres: this deep inside the brain mask
        skull_min_depth_mm=3.0,    # skull shell: below the skin layer ...
        skull_brain_gap_mm=1.0,    # ... and outside the dilated brain mask
        skull_dark_rel=0.25,       # ... and dark (cortical bone)
        vault_y_mm=30.0,           # vault = above eye level in the reference head frame
        face_y_mm=(-30.0, 30.0),   # mid face between mouth and eye level
        face_front_z_mm=-20.0,
        face_bone_depth_mm=8.0,
        skin_depth_mm=(0.5, 3.0),
        skin_y_mm=(-30.0, 70.0),
        skin_front_z_mm=0.0,
        mi_bins=32,
        step_mm=1.0, min_step_mm=0.01, iters=100,
        fail_shift_mm=6.0,
        sampler="lattice",
    ),
    # v2 (2026-11-07, after the gp_v1 tissue QC sheet): the v1 brain mask leaked through the brainstem into the
    # neck and tongue (opening 3 mm does not cut the cord); the v1 skull class (dark voxels) was sparse and
    # picked up the sinuses; the voxel lattice missed thin layers (skin 15 patches). v2: opening 7 mm on the brain
    # candidates, skull = geometric shell between the scalp and the brain (bone tables, diploe, CSF), one centre
    # per occupied grid cell, face_bone starts above the upper lip.
    "gp_v2": dict(
        patch_r_mm=12.0, grid_mm=14.0, max_per_class=120, head_rel_thr=0.15,
        brain_min_depth_mm=10.0, brain_rel_thr=0.30, brain_open_mm=7.0, brain_core_mm=12.0,
        skull_min_depth_mm=4.0, skull_max_depth_mm=12.0, skull_max_brain_dist_mm=15.0, skull_brain_gap_mm=0.0,
        skull_dark_rel=None, vault_y_mm=30.0,
        face_y_mm=(-15.0, 30.0), face_front_z_mm=-20.0, face_bone_depth_mm=8.0,
        skin_depth_mm=(0.5, 3.0), skin_y_mm=(-30.0, 70.0), skin_front_z_mm=0.0,
        mi_bins=32, step_mm=1.0, min_step_mm=0.01, iters=100, fail_shift_mm=6.0,
        sampler="cells",
    ),
}
# v3 (2026-11-07, after the gp_v2 tissue sheet): the brain component still continued through the medulla into
# the neck and tongue; cut it at the narrowest cross-section (foramen magnum) searched between these head-frame y.
CONFIGS["gp_v3"] = dict(CONFIGS["gp_v2"], foramen_search_y_mm=(-90.0, -20.0))
# v4 (2026-11-07): v3 did not cut (the reference FOV ends at y=-67 and the area profile has no medulla minimum:
# below eye level the threshold component merges with the deep soft tissue of face and neck). v4 keeps the
# brain component only inside the cranial cavity: above eye level, or behind the pharynx and above the
# cerebellum's lower edge (head-frame mm). Class definition, not a drawn map.
CONFIGS["gp_v4"] = dict(CONFIGS["gp_v2"], cranial_y_mm=32.0, posterior_fossa=dict(y_min=15.0, z_max=-85.0))
# y_min 15 (not -5): at -5 a suboccipital neck-muscle blob below the cerebellum stayed attached (tissue sheet).
# v5 (2026-11-08, the PI: "work on the bone structures, maybe skull strip; recompute the drift of bones and the
# different tissues"; gp_v4 sheet: a suboccipital muscle blob still inside the brain mask with brain patches, the
# geometric skull shell covered CSF and temporalis muscle, face_bone centres sat in nasal air and soft tissue).
# v5: brain = deepbet 1.0.2 mask (threshold 0.5, no dilation); skull = dark bone band 1.5-15 mm outside the brain
# with the diploe filled by a 3 mm closing, vault plus occiput; face_bone = dark mid-face voxels within 2 mm of
# bright tissue (cavity walls and cortical bone, not air interiors), eye globes excluded (sphere 14 mm around a
# centre 11 mm behind each iris landmark) and the nose / nasal cavity (|x| < 18 mm; the first v5 sheet put
# face_bone centres on septum cartilage and turbinates); every patch's MI uses only its own tissue (sphere AND class region
# dilated by region_dilate_mm), so a bone patch is driven by bone edges, not by scalp or brain.
CONFIGS["gp_v5"] = dict(
    CONFIGS["gp_v2"], brain_source="deepbet", deepbet_threshold=0.5,
    skull_dark_rel=0.25, bone_brain_gap_mm=1.5, bone_max_brain_dist_mm=15.0, bone_min_depth_mm=2.5,
    bone_close_mm=3.0, bone_near_bright_mm=3.0, vault_y_mm=30.0, occiput=dict(y_min=0.0, z_max=-80.0),
    face_y_mm=(-15.0, 30.0), face_front_z_mm=-20.0, face_bone_depth_mm=4.0, face_bright_rel=0.45,
    face_bone_near_bright_mm=2.0, nasal_exclude_abs_x_mm=18.0, eye_r_mm=14.0, eye_behind_iris_mm=11.0,
    skin_depth_mm=(0.5, 3.0), region_dilate_mm=3.0, patch_mask="tissue",
)
CLASSES = ("brain", "skull", "face_bone", "face_skin")


def get_config(name):
    """Explicit preprocessing version; an unset or unknown name raises (no silent default)."""
    if not name:
        raise ValueError("config name is required (e.g. gp_v1)")
    if name not in CONFIGS:
        raise KeyError(f"unknown config {name!r}; known: {sorted(CONFIGS)}")
    return dict(CONFIGS[name], name=name)


def ball(r_vox):
    r = np.asarray(r_vox, float)
    g = np.ogrid[tuple(slice(-int(np.ceil(x)), int(np.ceil(x)) + 1) for x in r)]
    return sum((gi / ri) ** 2 for gi, ri in zip(g, r)) <= 1.0


def grid_points(mask, spacing_vox, max_n):
    """Voxels of mask on a regular lattice (deterministic); thinned evenly to max_n."""
    s = np.maximum(1, np.round(spacing_vox).astype(int))
    idx = np.argwhere(mask)
    keep = np.all(idx % s == (s // 2), axis=1)
    pts = idx[keep]
    if len(pts) > max_n:
        pts = pts[np.linspace(0, len(pts) - 1, max_n).round().astype(int)]
    return pts


def cell_points(mask, sp_zyx, grid_mm, max_n):
    """One voxel per occupied grid cell (the voxel nearest the cell centre); works for thin shells, which a
    lattice misses. Deterministic; thinned evenly to max_n."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return idx
    mm = idx * np.asarray(sp_zyx, float)
    cell = np.floor(mm / grid_mm).astype(np.int64)
    d = np.linalg.norm(mm - (cell + 0.5) * grid_mm, axis=1)
    order = np.lexsort((d, cell[:, 2], cell[:, 1], cell[:, 0]))
    c = cell[order]
    first = np.r_[True, np.any(c[1:] != c[:-1], axis=1)]
    pts = idx[order][first]
    if len(pts) > max_n:
        pts = pts[np.linspace(0, len(pts) - 1, max_n).round().astype(int)]
    return pts


def centres_for(mask, sp_zyx, cfg):
    if cfg["sampler"] == "lattice":
        return grid_points(mask, cfg["grid_mm"] / np.asarray(sp_zyx), cfg["max_per_class"])
    if cfg["sampler"] == "cells":
        return cell_points(mask, sp_zyx, cfg["grid_mm"], cfg["max_per_class"])
    raise KeyError(f"unknown sampler {cfg['sampler']!r}")


def foramen_cut_y(brain, head_y, search_y, sp_zyx, bin_mm=2.0):
    """Head-frame y of the narrowest cross-section of the brain component within search_y (the foramen magnum:
    only the medulla passes; below it the component leaks into neck and tongue tissue)."""
    y = head_y[brain]
    lo, hi = search_y
    edges = np.arange(lo, hi + bin_mm, bin_mm)
    counts, _ = np.histogram(y, edges)
    if counts.sum() == 0:
        raise ValueError("brain component does not reach the foramen search range")
    area = counts * float(np.prod(sp_zyx)) / bin_mm  # mm^2 per slab
    return float(edges[int(np.argmin(area))] + bin_mm / 2)


def tissue_masks_v5(a, sp_zyx, hx, hy, hz, in_jaw, brain_ext, eyes_head, cfg):
    """gp_v5 classes. brain_ext: external brain mask (deepbet) on the grid of a; hx/hy/hz: head-frame coordinates
    per voxel; eyes_head: (2, 3) eye-globe centres in the head frame. Returns (centre masks, aux) where aux holds
    the per-class metric regions (region_<class>) and the brain mask."""
    from scipy import ndimage as ndi
    if brain_ext is None or brain_ext.shape != a.shape:
        raise ValueError("gp_v5 needs an external brain mask on the reference grid")
    p99 = np.percentile(a, 99)
    head = ndi.binary_fill_holes(ndi.gaussian_filter(a, 1) > cfg["head_rel_thr"] * p99)
    depth = ndi.distance_transform_edt(head, sampling=sp_zyx)
    lab, n = ndi.label(brain_ext)
    if n == 0:
        raise ValueError("external brain mask is empty")
    brain = ndi.binary_fill_holes(lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1))
    bdepth = ndi.distance_transform_edt(brain, sampling=sp_zyx)
    dist_brain = ndi.distance_transform_edt(~brain, sampling=sp_zyx)
    sm = ndi.gaussian_filter(a, 0.7)
    dark = sm < cfg["skull_dark_rel"] * p99
    band = head & (dist_brain > cfg["bone_brain_gap_mm"]) & (dist_brain <= cfg["bone_max_brain_dist_mm"]) \
        & (depth > cfg["bone_min_depth_mm"])
    bright = sm > cfg["face_bright_rel"] * p99
    dist_bright = ndi.distance_transform_edt(~bright, sampling=sp_zyx)
    # cortical bone touches bright diploe or scalp fat; air-sinus interiors (sphenoid, frontal) do not
    bone = dark & band & (dist_bright <= cfg["bone_near_bright_mm"])
    bone = ndi.binary_closing(bone, structure=ball(cfg["bone_close_mm"] / sp_zyx)) & band
    oc = cfg["occiput"]
    skull = bone & ((hy > cfg["vault_y_mm"]) | ((hy > oc["y_min"]) & (hz < oc["z_max"])))
    eyes = np.zeros(a.shape, bool)
    for e in np.asarray(eyes_head, float):
        eyes |= (hx - e[0]) ** 2 + (hy - e[1]) ** 2 + (hz - e[2]) ** 2 <= cfg["eye_r_mm"] ** 2
    near_bright = dist_bright <= cfg["face_bone_near_bright_mm"]
    face_bone = head & dark & near_bright & ~brain & ~eyes & ~in_jaw & (depth > cfg["face_bone_depth_mm"]) \
        & (hy > cfg["face_y_mm"][0]) & (hy < cfg["face_y_mm"][1]) & (hz > cfg["face_front_z_mm"]) \
        & (np.abs(hx) > cfg["nasal_exclude_abs_x_mm"])  # nose and nasal cavity: cartilage, swelling mucosa
    skin = head & (depth > cfg["skin_depth_mm"][0]) & (depth < cfg["skin_depth_mm"][1]) \
        & (hy > cfg["skin_y_mm"][0]) & (hy < cfg["skin_y_mm"][1]) & (hz > cfg["skin_front_z_mm"])
    out = {"brain": bdepth > cfg["brain_core_mm"], "skull": skull, "face_bone": face_bone, "face_skin": skin}
    dil = ball(cfg["region_dilate_mm"] / sp_zyx)
    regions = {"brain": brain, "skull": ndi.binary_dilation(skull, dil),
               "face_bone": ndi.binary_dilation(face_bone, dil),
               # skin: the skin band and the air just outside it (the air-skin edge carries the signal)
               "face_skin": ndi.binary_dilation(skin, dil) & ((depth < cfg["skin_depth_mm"][1] + 1) | ~head)}
    return out, {"head": head, "brain_mask": brain, **{f"region_{k}": v for k, v in regions.items()}}


def tissue_masks(a, sp_zyx, head_frame_y, head_frame_z, in_jaw, cfg):
    """Tissue class masks on the reference array a (z, y, x). head_frame_y/z: reference head-frame coordinates of
    every voxel (same shape). in_jaw: boolean mask of the mandible ellipsoid. Returns dict of masks + aux."""
    from scipy import ndimage as ndi
    p99 = np.percentile(a, 99)
    head = ndi.binary_fill_holes(ndi.gaussian_filter(a, 1) > cfg["head_rel_thr"] * p99)
    depth = ndi.distance_transform_edt(head, sampling=sp_zyx)
    cand = head & (depth > cfg["brain_min_depth_mm"]) & (ndi.gaussian_filter(a, 0.7) > cfg["brain_rel_thr"] * p99)
    cand = ndi.binary_opening(cand, structure=ball(cfg["brain_open_mm"] / sp_zyx))
    lab, n = ndi.label(cand)
    if n == 0:
        raise ValueError("skull strip found no brain component")
    brain = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    if cfg.get("foramen_search_y_mm") is not None:
        brain &= head_frame_y > foramen_cut_y(brain, head_frame_y, cfg["foramen_search_y_mm"], sp_zyx)
        lab, n = ndi.label(brain)
        brain = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    if cfg.get("cranial_y_mm") is not None:
        pf = cfg["posterior_fossa"]
        brain &= (head_frame_y > cfg["cranial_y_mm"]) | ((head_frame_y > pf["y_min"]) & (head_frame_z < pf["z_max"]))
        lab, n = ndi.label(brain)
        brain = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    brain = ndi.binary_fill_holes(ndi.binary_closing(brain, structure=ball(3.0 / sp_zyx)))
    bdepth = ndi.distance_transform_edt(brain, sampling=sp_zyx)
    dist_brain = ndi.distance_transform_edt(~brain, sampling=sp_zyx)
    near_brain = dist_brain <= cfg["skull_brain_gap_mm"]
    y, z = head_frame_y, head_frame_z
    if cfg["skull_dark_rel"] is not None:  # v1: dark voxels
        shell = (ndi.gaussian_filter(a, 0.7) < cfg["skull_dark_rel"] * p99) & (depth > cfg["skull_min_depth_mm"])
    else:  # v2: geometric shell between scalp and brain
        shell = ((depth > cfg["skull_min_depth_mm"]) & (depth < cfg["skull_max_depth_mm"])
                 & (dist_brain <= cfg["skull_max_brain_dist_mm"]))
    out = {
        "brain": bdepth > cfg["brain_core_mm"],
        "skull": head & ~near_brain & ~brain & shell & (y > cfg["vault_y_mm"]),
        "face_bone": head & ~brain & ~near_brain & (depth > cfg["face_bone_depth_mm"]) & ~in_jaw
                     & (y > cfg["face_y_mm"][0]) & (y < cfg["face_y_mm"][1]) & (z > cfg["face_front_z_mm"]),
        "face_skin": head & (depth > cfg["skin_depth_mm"][0]) & (depth < cfg["skin_depth_mm"][1])
                     & (y > cfg["skin_y_mm"][0]) & (y < cfg["skin_y_mm"][1]) & (z > cfg["skin_front_z_mm"]),
    }
    return out, {"head": head, "brain_mask": brain}


def patch_shift(ref_img, mov_img, T, centre_idx_xyz, cfg, region_zyx=None):
    """Translation u (fixed LPS, mm) such that reference point p matches the session at T(p + u), from a sphere
    of radius patch_r_mm around the reference voxel centre_idx_xyz, optionally intersected with a tissue region
    (bool array z, y, x on the reference grid). Returns u, final MI, iterations."""
    import SimpleITK as sitk
    sp = np.array(ref_img.GetSpacing())
    half = np.ceil((cfg["patch_r_mm"] + 4.0) / sp).astype(int)
    lo = np.maximum(np.asarray(centre_idx_xyz) - half, 0)
    hi = np.minimum(np.asarray(centre_idx_xyz) + half + 1, np.array(ref_img.GetSize()))
    fix = sitk.RegionOfInterest(ref_img, [int(x) for x in hi - lo], [int(x) for x in lo])
    n = np.array(fix.GetSize())
    gx, gy, gz = np.meshgrid(*[(np.arange(k) + l - c) * s for k, l, c, s in zip(n, lo, centre_idx_xyz, sp)],
                             indexing="ij")
    m = ((gx ** 2 + gy ** 2 + gz ** 2) <= cfg["patch_r_mm"] ** 2).transpose(2, 1, 0)
    if region_zyx is not None:
        m &= region_zyx[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    if m.sum() < 50:
        raise RuntimeError("patch mask has fewer than 50 voxels")
    mask = sitk.GetImageFromArray(m.astype(np.uint8))
    mask.CopyInformation(fix)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(cfg["mi_bins"])
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.NONE)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(cfg["step_mm"], cfg["min_step_mm"], cfg["iters"],
                                               relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetMovingInitialTransform(T)
    R.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    out = R.Execute(sitk.Cast(fix, sitk.sitkFloat32), sitk.Cast(mov_img, sitk.sitkFloat32))
    while hasattr(out, "GetNumberOfTransforms"):
        out = out.GetNthTransform(out.GetNumberOfTransforms() - 1)
    u = np.array(sitk.TranslationTransform(out).GetOffset())
    return u, float(R.GetMetricValue()), int(R.GetOptimizerIteration())


def transform_from_params(tp):
    """Euler3D transform from np.r_[matrix(9), translation(3), center(3)] (the saved ageing_delta convention)."""
    import SimpleITK as sitk
    tp = np.asarray(tp, float)
    T = sitk.Euler3DTransform()
    T.SetCenter(tuple(tp[12:15]))
    T.SetMatrix(tuple(tp[:9]), 1e-5)
    T.SetTranslation(tuple(tp[9:12]))
    return T


def deepbet_mask(t1_path, ref_img, out_dir, threshold):
    """Brain mask from deepbet (Fisch et al., installed package 1.0.2) on the reference T1, cached in out_dir;
    returned as bool (z, y, x) on the SimpleITK grid of ref_img (checked)."""
    import SimpleITK as sitk
    path = os.path.join(out_dir, "deepbet_mask_ref.nii.gz")
    if not os.path.exists(path):
        from deepbet import run_bet
        run_bet([t1_path], mask_paths=[path], threshold=threshold, n_dilate=0, no_gpu=True)
    m = sitk.ReadImage(path)
    if m.GetSize() != ref_img.GetSize() or not np.allclose(m.GetOrigin(), ref_img.GetOrigin(), atol=1e-3):
        raise ValueError("deepbet mask is not on the reference grid")
    return sitk.GetArrayFromImage(m) > 0


def head_centre_lps(img, rel_thr):
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    head = ndi.binary_fill_holes(ndi.gaussian_filter(a, 1) > rel_thr * np.percentile(a, 99))
    c = np.argwhere(head).mean(0)[::-1]
    return np.array(img.TransformContinuousIndexToPhysicalPoint(tuple(float(x) for x in c)))


def main():
    import SimpleITK as sitk
    import ageing_delta as ad
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("out")
    ap.add_argument("ref_dir")
    ap.add_argument("rows", nargs="*", type=int, help="none = build and save the reference masks only")
    args = ap.parse_args()
    cfg = get_config(args.config)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    ref = np.load(os.path.join(args.ref_dir, "mesh.npz"))
    meta = json.load(open(os.path.join(args.ref_dir, "meta.json")))
    o, H = ref["o"], ref["H"]
    ref_t1 = ad.t1_path(ad.REF_ROW)[0]
    if os.path.basename(ref_t1) != meta["t1"]:
        raise ValueError("reference mesh was not built from the reference row")
    ref_img = sitk.ReadImage(ref_t1)
    a = sitk.GetArrayFromImage(ref_img).astype(np.float32)
    sp_zyx = np.array(ref_img.GetSpacing())[::-1]
    zz, yy, xx = np.indices(a.shape)
    idx = np.c_[xx.ravel(), yy.ravel(), zz.ravel()].astype(float)
    D = np.array(ref_img.GetDirection()).reshape(3, 3)
    lps = np.array(ref_img.GetOrigin()) + (idx * np.array(ref_img.GetSpacing())) @ D.T
    h = ad.to_head(lps @ ad.RAS2LPS, o, H)
    del idx, lps, zz, yy, xx
    in_jaw = ad.in_jaw_ellipsoid(h).reshape(a.shape)
    if cfg.get("brain_source") == "deepbet":
        brain_ext = deepbet_mask(ref_t1, ref_img, args.out, cfg["deepbet_threshold"])
        iris = ref["L3_head"]
        if len(iris) < 478:
            raise ValueError("reference landmarks lack the iris points 468-477")
        eyes = np.array([iris[468:473].mean(0), iris[473:478].mean(0)])
        eyes[:, 2] -= cfg["eye_behind_iris_mm"]  # globe centre behind the iris (head-frame z points out of the face)
        hs = [h[:, i].reshape(a.shape) for i in range(3)]
        masks, aux = tissue_masks_v5(a, sp_zyx, *hs, in_jaw, brain_ext, eyes, cfg)
        del hs
    else:
        masks, aux = tissue_masks(a, sp_zyx, h[:, 1].reshape(a.shape), h[:, 2].reshape(a.shape), in_jaw, cfg)
    del h
    regions = {c: aux.get(f"region_{c}") for c in CLASSES} if cfg.get("patch_mask") == "tissue" \
        else dict.fromkeys(CLASSES)
    centres = {c: centres_for(masks[c], sp_zyx, cfg) for c in CLASSES}
    np.savez_compressed(os.path.join(args.out, "tissue_ref.npz"), config=cfg["name"],
                        **{f"mask_{k}": v for k, v in masks.items()}, brain_mask=aux["brain_mask"],
                        **{f"region_{k}": v for k, v in regions.items() if v is not None},
                        **{f"centres_{k}": v for k, v in centres.items()})
    print(json.dumps({"config": cfg["name"], "centres": {k: len(v) for k, v in centres.items()}}), flush=True)
    if not args.rows:
        return
    cmask = ad.cranium_mask(ref_img, o, H)
    summary = []
    for row in args.rows:
        path, info = ad.t1_path(row)
        t0 = time.time()
        rec = {"row": row, "session": int(info["session"]), "run": int(info["run"]), "model": info["model"],
               "age": float(info["age"]), "config": cfg["name"]}
        final = os.path.join(args.out, f"patches_{row}.npz")
        part = os.path.join(args.out, f"patches_{row}.partial.npz")
        if os.path.exists(final):  # resume at row level (crash, reboot, spot preemption)
            print(json.dumps({"row": row, "stage": "skip_done"}), flush=True)
            continue
        try:
            mov = sitk.ReadImage(path)
            P, X, U, MI, IT, CL = [], [], [], [], [], []
            if os.path.exists(part):  # resume inside a row: same config and rigid transform as saved
                z = np.load(part)
                if str(z["config"]) != cfg["name"]:
                    raise ValueError(f"partial file {part} is from config {z['config']}")
                T = transform_from_params(z["transform"])
                P, X, U, MI, IT, CL = (list(z[k]) for k in ("p_ref", "x_ses", "u", "mi", "iters", "cls"))
                rec.update(start=str(z["start"]), mi_cranium=float(z["mi_cranium"]), resumed_at=len(CL))
            else:
                T, metric = ad.register(ref_img, mov, cmask)
                rec.update(start=ad.register.last["start"], mi_cranium=float(metric))
            tparams = np.r_[T.GetMatrix(), T.GetTranslation(), T.GetCenter()]
            print(json.dumps({"row": row, "stage": "rigid_done", "resumed_at": len(CL),
                              "t_s": round(time.time() - t0)}), flush=True)
            n_all = sum(len(v) for v in centres.values())
            plan = [(ci, c, zyx) for ci, c in enumerate(CLASSES) for zyx in centres[c]]
            if CL:  # the resumed patches must be exactly the first ones of the current plan
                done_p = np.array([ref_img.TransformIndexToPhysicalPoint(tuple(int(v) for v in zyx[::-1]))
                                   for _, _, zyx in plan[:len(CL)]])
                if not np.allclose(done_p, np.array(P), atol=1e-3):
                    raise ValueError("partial patches do not match the current patch plan (masks changed?)")
            todo = plan[len(CL):]
            for ci, c, zyx in todo:
                ixyz = zyx[::-1]
                p = np.array(ref_img.TransformIndexToPhysicalPoint(tuple(int(v) for v in ixyz)))
                try:
                    u, mi, it = patch_shift(ref_img, mov, T, ixyz, cfg, regions[c])
                except RuntimeError:
                    u, mi, it = np.full(3, np.nan), np.nan, -1
                P.append(p); X.append(T.TransformPoint(tuple(p))); U.append(u); MI.append(mi); IT.append(it)
                CL.append(ci)
                if len(CL) % 25 == 0:
                    np.savez(part + ".tmp.npz", p_ref=np.array(P), x_ses=np.array(X), u=np.array(U),
                             mi=np.array(MI), iters=np.array(IT), cls=np.array(CL), transform=tparams,
                             config=cfg["name"], start=rec["start"], mi_cranium=rec["mi_cranium"])
                    os.replace(part + ".tmp.npz", part)  # atomic: a crash never leaves a half-written file
                    el = time.time() - t0
                    print(json.dumps({"row": row, "patches": f"{len(CL)}/{n_all}", "t_s": round(el)}), flush=True)
            U = np.array(U)
            ok = np.isfinite(U).all(1) & (np.linalg.norm(np.nan_to_num(U, nan=1e9), axis=1) <= cfg["fail_shift_mm"])
            np.savez_compressed(final, p_ref=np.array(P), x_ses=np.array(X),
                                u=U, mi=np.array(MI), iters=np.array(IT), cls=np.array(CL), ok=ok,
                                head_centre_ses=head_centre_lps(mov, cfg["head_rel_thr"]),
                                transform=tparams)
            if os.path.exists(part):
                os.remove(part)
            cl = np.array(CL)
            rec["median_abs_u_mm"] = {c: float(np.median(np.linalg.norm(U[(cl == i) & ok], axis=1)))
                                      if ((cl == i) & ok).any() else None for i, c in enumerate(CLASSES)}
            rec["ok_frac"] = {c: float(ok[cl == i].mean()) if (cl == i).any() else None for i, c in enumerate(CLASSES)}
            rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - per session, recorded
            rec.update(status=f"error:{type(e).__name__}", detail=str(e)[:200])
        summary.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(summary, open(os.path.join(args.out, "gradnl.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
