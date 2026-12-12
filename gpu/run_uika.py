"""UIKA (CVPR 2026, pose-free Gaussian head avatar) on every view (env: uika; repo: $UIKA_REPO, default
~/mriface/repos/UIKA, run from it; official weights model_zoo/uika/uika.safetensors, configs/infer_uika.yaml).

Protocol (fixed): one-shot, one reference image per call, the method's own preprocessing (VGGHead crop with
expand_scale 1.5, StyleMatte matting, pad to square, mask-centred square crop, resize to 512), default config,
seed 0, FP32, no retries. If VGGHead finds no head UIKA's own documented fallback (whole image) applies and the
npz carries head_fallback=1.

What UIKA does and does not estimate (read from uika/models/modeling_uika.py, uika/runners/infer/*):
- The model maps reference images to ONE canonical avatar: Gaussians anchored on the FLAME UV texels in canonical
  space (cano_shape=True: zero betas, identity lives in the predicted xyz offsets). It estimates NO camera, NO head
  pose and NO expression of the input. Pose, expression and cameras come only from the driving motion
  (transforms.json + flame_param), which is a separate input. The README states the references "DO NOT require FLAME
  pose/shape estimation or camera estimation".
- Therefore "reconstruct the input state" is implemented as: avatar animated with all-zero FLAME parameters
  (renderer.animate_gs with expr = rotation = neck = jaw = eyes = translation = 0), i.e. the neutral canonical
  state. There is no estimate of the input's own expression to apply.
- Camera: UIKA has no camera estimate, so the camera is derived from UIKA's OWN dense correspondences, nothing else.
  Its FUVT module predicts, for every foreground pixel of the 512 x 512 model input, the UV texel of the canonical
  head surface (model.uv_wrapper, the same map UIKA uses to unwrap the image into UV space). Each texel owns exactly
  one Gaussian (row-major order of renderer.uv_valid_mask_flatten, texel index = round(v*383)*384 + round(u*383),
  as in uv_reproject). That gives 2D-3D pairs (pixel, Gaussian centre of the same avatar). A scaled-orthographic
  (affine) camera is fitted by least squares with iterative 20 % trimming (6 iterations): x_img = A X + t, A (2x3)
  -> s * R2 by SVD, r3 = r1 x r2 (r3 points into the scene for x right / y down), z_px = -s * r3 . X, so z is
  positive toward the viewer and in the same px scale as x, y. No ground-truth camera, focal length or landmark of
  the bundle is used. For the few-shot mode the camera is fitted on the frontal reference (index 0) only.
- Geometry (protocol change 2026-11-08): V = ALL Gaussian centres of the zero-parameter animated avatar (every one is a
  FLAME head UV texel; no shoulders, teeth or oral Gaussians are enabled), no opacity threshold; V_op05 = the
  opacity >= 0.5 subset (sensitivity key), both through that
  camera, then UIKA's input crop undone: model px = ((x_orig - x0) + pad_left - left) * 512 / (2 half_w) (and y, with
  half_h), where (x0, y0) is the head-crop corner, pad_* the pad_to_square offsets and (left, top, half_w, half_h)
  those of center_crop_according_to_mask (arithmetic copied from uika/runners/infer/reference.py and checked below by
  warping the original onto the model input). Corner convention: pixel i spans [i, i+1), as the rest of the pipeline.
- V_mean: FLAME head template (zero shape, expression and pose; FlameHeadSubdivided subdivide_num=0, no teeth, no
  shoulders, the mesh used by UIKA's own motion visualisation) through the same fitted camera of that view: the
  identity-free control. lmk68_px: first 68 of the FLAME landmark embedding of that template through the same
  camera (template landmarks, so a few px of identity difference are expected on top of the coordinate check).
Usage: python run_uika.py BUNDLE            (method "uika", every view)
       python run_uika.py BUNDLE --fewshot  (method "uika_fs3": the three grid_y{+000,-030,+030}_p+00_f050 renders
                                             together, geometry projected into the frontal frame, frontal view only;
                                             every other view gets status error:NotInFewShotSet)
"""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import load_scan, peak_mem_mb, run_views, scans  # noqa: E402

OPACITY_MIN, UV_RES, TRIM, FIT_IT = 0.5, 384, 0.8, 6
# few-shot input views, the first is the output frame; UIKA_FS_VIEWS (comma list) names other views, e.g. real photos
# (Case A: photo_1,photo_3,photo_4); the renders' set below is the protocol default and is written to the log
FS_VIEWS = (os.environ.get("UIKA_FS_VIEWS") or "grid_y+000_p+00_f050,grid_y-030_p+00_f050,grid_y+030_p+00_f050").split(",")
FRONT = FS_VIEWS[0]


def ref_geometry(shape_hw, crop, mask):
    """Original px -> model px (affine, corner convention) for UIKA's reference preprocessing, copied arithmetic."""
    x0, y0, x1, y1 = crop
    h, w = y1 - y0, x1 - x0
    T = max(h, w)
    pad_top, pad_left = (T - h) // 2, (T - w) // 2
    ys, xs = np.where(mask > 0)  # mask here is the thresholded matte pasted into the padded square
    cx = cy = T // 2
    half_w = max(abs(cx - xs.min()), abs(cx - xs.max()), 1)
    half_h = max(abs(cy - ys.min()), abs(cy - ys.max()), 1)
    if half_h / half_w >= 1.0:
        half_w = round(half_h / 1.0)
    else:
        half_h = round(half_w * 1.0)
    half_h, half_w = min(max(half_h, 1), cy), min(max(half_w, 1), cx)
    left, top = cx - half_w, cy - half_h
    # model px = ((orig - corner) + pad - crop_offset) * scale
    return dict(x0=x0, y0=y0, pad_left=pad_left, pad_top=pad_top, left=left, top=top,
                fx=512.0 / (2 * half_w), fy=512.0 / (2 * half_h))


def to_original(P, g):
    """(n,3) model-frame V (x, y, z px) -> original px frame (z in original px scale)."""
    out = np.empty_like(P, dtype=np.float64)
    out[:, 0] = P[:, 0] / g["fx"] - g["pad_left"] + g["left"] + g["x0"]
    out[:, 1] = P[:, 1] / g["fy"] - g["pad_top"] + g["top"] + g["y0"]
    out[:, 2] = P[:, 2] / (0.5 * (g["fx"] + g["fy"]))
    return out


def fit_affine_camera(px, X):
    """Trimmed least-squares affine camera px = X A^T + t; returns (R2 (2,3), s, t (2,), r3, rmse_px)."""
    keep = np.ones(len(px), bool)
    for _ in range(FIT_IT):
        Xh = np.c_[X[keep], np.ones(keep.sum())]
        sol, *_ = np.linalg.lstsq(Xh, px[keep], rcond=None)  # (4, 2)
        A, t = sol[:3].T, sol[3]
        res = np.linalg.norm(X @ A.T + t - px, axis=1)
        keep = res <= np.quantile(res, TRIM)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    R2, s = U @ Vt, float(S.mean())
    r3 = np.cross(R2[0], R2[1])
    return R2, s, t, r3, float(np.sqrt((res[keep] ** 2).mean()))


def project(X, cam):
    R2, s, t, r3, _ = cam
    xy = s * X @ R2.T + t
    return np.c_[xy, -s * (X @ r3)]


class Uika:
    def __init__(self, repo):
        import torch
        sys.path.insert(0, repo)
        os.chdir(repo)
        sys.argv = ["run_uika", "--config", "configs/infer_uika.yaml",
                    "inference.image_input=assets/ref/guanyu.png", "inference.motion_dir=assets/motion/0000",
                    "inference.output_dir=/tmp/uika_unused"]
        torch.manual_seed(0)
        np.random.seed(0)
        from uika.runners.infer.uika import UIKAInferrer
        from uika.runners.infer import reference as R
        self.torch, self.R = torch, R
        self.inf = UIKAInferrer()
        self.model, self.cfg, self.dev = self.inf.model, self.inf.cfg, self.inf.device
        ic = self.cfg.inference
        self.ic = ic
        self.matting = R.LazyMattingEngine(ic.matting.weights, self.dev)
        self.det = R.LazyHeadDetector(ic.head_detection.weights, self.dev, float(ic.head_detection.confidence_threshold))
        self.patch = R.infer_encoder_patch_size(str(self.cfg.model.encoder_type))
        from uika.models.rendering.flame_model.flame_subdivide import FlameHeadSubdivided
        hp = "model_zoo/human_parametric_models"
        self.tmpl = FlameHeadSubdivided(300, 100, add_teeth=False, add_shoulder=False,
                                        flame_model_path=f"{hp}/flame2023.pkl",
                                        flame_lmk_embedding_path=f"{hp}/landmark_embedding_with_eyes.npy",
                                        flame_template_mesh_path=f"{hp}/head_template_mesh.obj",
                                        flame_parts_path=f"{hp}/FLAME_masks.pkl", subdivide_num=0).to(self.dev)
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        with torch.no_grad():
            v0 = self.tmpl.get_cano_verts(z(1, 300))
            ret = self.tmpl.animation_forward(v0, z(1, 300), z(1, 100), z(1, 3), z(1, 3), z(1, 3), z(1, 6), z(1, 3),
                                              zero_centered_at_root_node=False, return_landmarks=True,
                                              return_verts_cano=False, static_offset=None)
        self.v_tmpl = ret["animated"][0].cpu().numpy().astype(np.float64)
        self.lmk_tmpl = ret["landmarks"][0, :68].cpu().numpy().astype(np.float64)
        mask = self.model.renderer.uv_valid_mask_flatten.to(self.dev)
        self.uv_valid = mask
        self.uv_lut = torch.cumsum(mask.long(), 0) - 1

    def prepare(self, png):
        """UIKA's own reference preprocessing for one image + the geometry of that preprocessing."""
        import warnings
        from PIL import Image
        R = self.R
        rgb = np.asarray(Image.open(png).convert("RGB")).astype(np.float32) / 255.0
        bbox = self.det.detect(rgb, str(png))
        fallback = bbox is None
        if fallback:
            warnings.warn(f"UIKA head detector found no head, whole-image fallback: {png}")
            crop = (0, 0, rgb.shape[1], rgb.shape[0])
        else:
            crop = R.clip_bbox_xyxy(R.expand_bbox_xyxy(bbox, float(self.ic.head_detection.expand_scale)),
                                    width=rgb.shape[1], height=rgb.shape[0])
        crop_rgb = R.crop_to_bbox(rgb, crop)
        m = self.matting(crop_rgb)
        m = (m[:, :, 0] if m.ndim == 3 else m).astype(np.float32)
        img, msk = R.preprocess_reference_image(crop_rgb, m, source_size=int(self.ic.source_size),
                                                patch_size=self.patch, background_color=1.0)
        # geometry: padded square holding the thresholded matte
        mt = (m > 0.7).astype(np.float32)
        h, w = mt.shape
        T = max(h, w)
        mp = np.zeros((T, T), np.float32)
        mp[(T - h) // 2:(T - h) // 2 + h, (T - w) // 2:(T - w) // 2 + w] = mt
        g = ref_geometry(rgb.shape[:2], crop, mp)
        g["fallback"] = fallback
        # check: warp the original onto the model input, compare where the model mask is 1
        import cv2
        Mx = np.array([[g["fx"], 0, (-g["x0"] + g["pad_left"] - g["left"]) * g["fx"]],
                       [0, g["fy"], (-g["y0"] + g["pad_top"] - g["top"]) * g["fy"]]], np.float64)
        warp = cv2.warpAffine(rgb, Mx, (512, 512), flags=cv2.INTER_AREA, borderValue=1.0)
        mm = msk[0, 0].numpy() > 0.99
        g["warp_check"] = float(np.abs(warp[mm] - img[0].permute(1, 2, 0).numpy()[mm]).mean()) if mm.sum() else -1.0
        return img, msk, g

    def avatar(self, imgs, msks):
        """Canonical Gaussians + the FUVT pixel->UV map of reference 0. Mirrors ModelUIKA.forward up to the decoder."""
        torch, m = self.torch, self.model
        images = torch.cat(imgs, 0).unsqueeze(0).to(self.dev, torch.float32)
        masks = torch.cat(msks, 0).unsqueeze(0).to(self.dev, torch.float32)
        with torch.no_grad():
            from uika.models.uv_modules import uv_reproject
            pixel_uv = m.uv_wrapper(images)
            per_view_uv, agg_uv = uv_reproject(rgb_image=images, mask=masks, uv_map=pixel_uv,
                                               per_view_uv_size=int(images.shape[-1]), aggregated_uv_size=m.uv_attr_map_size)
            tokens = m.forward_uv_token(images, per_view_uv)
            betas = torch.zeros(1, int(self.cfg.model.shape_param_dim), device=self.dev)
            v_cano = m.renderer.get_shaped_cano_verts(betas, self.dev)
            gs = m.gs_decoder(tokens, v_cano, agg_uv)[0]
            z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
            flame = {"expr": z(1, 100), "rotation": z(1, 3), "neck_pose": z(1, 3), "jaw_pose": z(1, 3),
                     "eyes_pose": z(1, 6), "translation": z(1, 3), "betas": z(betas.shape[1])}
            gs0 = m.renderer.animate_gs(gs, flame)[0]
        return gs0, pixel_uv[0, 0], masks[0, 0, 0]

    def correspondences(self, gs0, uv, mask):
        torch = self.torch
        fg = mask > 0.5
        rows, cols = torch.nonzero(fg, as_tuple=True)
        u = uv[0][rows, cols].clamp(0, 1)
        v = uv[1][rows, cols].clamp(0, 1)
        flat = (v * (UV_RES - 1)).round().long() * UV_RES + (u * (UV_RES - 1)).round().long()
        ok = self.uv_valid[flat]
        gi = self.uv_lut[flat][ok]
        px = torch.stack([cols[ok] + 0.5, rows[ok] + 0.5], 1).float().cpu().numpy().astype(np.float64)
        return px, gs0.xyz[gi].detach().cpu().numpy().astype(np.float64), int(fg.sum()), int(ok.sum())

    def run(self, refs):
        """refs: list of png paths, reference 0 is the target frame. Returns dict for the npz (original px)."""
        pre = [self.prepare(p) for p in refs]
        gs0, uv, mask = self.avatar([p[0] for p in pre], [p[1] for p in pre])
        g = pre[0][2]
        px, X, nfg, nmatch = self.correspondences(gs0, uv, mask)
        if nmatch < 200:
            raise RuntimeError(f"too few UV correspondences ({nmatch} of {nfg} foreground pixels)")
        cam = fit_affine_camera(px, X)
        keep = (gs0.opacity[:, 0] >= OPACITY_MIN).detach().cpu().numpy()
        Xg = gs0.xyz.detach().cpu().numpy().astype(np.float64)[keep]
        Xall = gs0.xyz.detach().cpu().numpy().astype(np.float64)
        out = {"V": to_original(project(Xall, cam), g), "V_op05": to_original(project(Xg, cam), g),
               "V_mean": to_original(project(self.v_tmpl, cam), g),
               "lmk68_px": to_original(project(self.lmk_tmpl, cam), g)[:, :2],
               "head_fallback": float(g["fallback"]), "fit_rmse_model_px": cam[4], "n_gaussians_used": float(keep.sum()),
               "uv_matches": float(nmatch), "preproc_warp_check": g["warp_check"]}
        return out


def main():
    bundle = sys.argv[1]
    fewshot = "--fewshot" in sys.argv
    repo = os.environ.get("UIKA_REPO", os.path.expanduser("~/mriface/repos/UIKA"))
    bundle = os.path.abspath(bundle)
    u = Uika(repo)
    if not fewshot:
        def fn(png, lm68, f_px, size):
            return u.run([png])
        run_views(bundle, "uika", "UIKA uika.safetensors (infer_uika.yaml, one-shot, zero-parameter state)", fn)
        return
    method = "uika_fs3"
    print(json.dumps({"method": method, "fs_views": FS_VIEWS}), flush=True)
    for scan in scans(bundle):
        meta = load_scan(bundle, scan)
        out = os.path.join(bundle, scan, f"pred_{method}")
        os.makedirs(out, exist_ok=True)
        for name in meta["names"]:
            name = str(name)
            t0 = time.time()
            if name != FRONT:
                payload = {"status": "error:NotInFewShotSet"}
            else:
                try:
                    res = u.run([os.path.join(bundle, scan, "views", n + ".png") for n in FS_VIEWS])
                    payload = {"status": "ok", **{k: np.asarray(v, np.float32) for k, v in res.items()}}
                except Exception as e:  # noqa: BLE001 - recorded per view, never silent
                    traceback.print_exc()
                    payload = {"status": f"error:{type(e).__name__}"}
            payload.update({"method": method, "method_version": "UIKA uika.safetensors, 3 references, zero-parameter state",
                            "runtime_s": time.time() - t0, "peak_gpu_mem_mb": peak_mem_mb()})
            np.savez_compressed(os.path.join(out, name + ".npz"), **payload)
            print(scan, name, payload["status"], flush=True)


if __name__ == "__main__":
    main()
