"""LAM-20K (Large Avatar Model, one-shot Gaussian head avatar) on every view (env: lam; repo: $LAM_REPO with
model_zoo/ filled per its README; official weights model_zoo/lam_models/releases/lam/lam-20k/step_045500/).

Pipeline = LAM's own app_lam.py (core_fn), untouched, one view at a time, seed 0, no per-view tuning:
  1. FlameTrackingSingleImage (LAM's tracker): VGGHead face box, box expanded x1.65 (square-ish, int-truncated),
     cropped from the ORIGINAL render and resized to 1024 x 1024, matting, 68-pt alignment, VHAP FLAME fit.
     The tracker returns, for the 1024 crop, the FLAME parameters (shape, expression, pose, translation) and a camera
     (transforms.json: c2w in the NeRF/OpenGL convention, fl_x, fl_y, cx, cy in 1024-crop px).
  2. ModelLAM.infer_single_view with the INPUT's own tracked FLAME parameters (reconstruction of the input state, not an
     animation). app_lam halves the intrinsics (0.5) and renders 512 px, so the render frame is the crop at 512 px.
  3. ALL 20,018 posed Gaussian centres of that call (FLAME world space, no opacity threshold; all are head-attached
     subdivided-FLAME vertices). V_op05 = the subset with opacity >= 0.5 (the earlier rule).
Camera / crop convention used here (the method's OWN camera, nothing re-estimated):
  c2w_cv = _load_pose(c2w) (columns y, z negated: OpenCV, x right, y down, z forward); Xc = inv(c2w_cv) X;
  render px  u = fx Xc_x / Xc_z + cx, v = fy Xc_y / Xc_z + cy   (corner origin, cx = cy = 256, fx, fy halved)
  original px  x = x1 + u * w / 512,  y = y1 + v * h / 512   where (x1, y1, x2, y2) is the int box of the x1.65 crop
  in the original image and w = x2 - x1, h = y2 - y1 (the crop is resized w x h -> 1024, then halved to 512; the
  box is read from LAM's own expand_bbox call, recorded by a wrapper, not recomputed).
  z = -(Xc_z - median Xc_z) * f_orig / median Xc_z, with f_orig = fx * w / 512 (px per camera unit at the median depth):
  depth in the same px scale as x and y, positive toward the viewer (smaller camera depth = larger z).
V_mean ("meanface" control): the same FLAME head with zero shape (betas = 0) but the input's tracked expression,
  jaw, neck, eyes, global rotation and translation, same camera and same mapping. Vertices of the subdivided FLAME
  (flame_subdivide_num 1), i.e. every vertex, not only the Gaussians.
lmk68_px: FLAME landmarks (flame_model landmark embedding, first 68 in iBUG order) of the TRACKED shape with the tracked
  pose, through the same camera and mapping, in original px (method's own model, not the 2D detector).
Failure: no face / tracker error -> no_face / error:<Exception> via common.run_views.
Usage: python run_lam.py BUNDLE        (LAM_DEBUG_DIR=<dir> additionally saves the 512 px render and mask per view)
"""
import os
import sys
import tempfile
import shutil

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import run_views  # noqa: E402

RENDER = 512
OPACITY_MIN = 0.5
SEED = 0
MODEL_NAME = "model_zoo/lam_models/releases/lam/lam-20k/step_045500/"
CONFIG = "configs/inference/lam-20k-8gpu.yaml"


def project_to_original(Xw, c2w_cv, K, box):
    """Xw (n, 3) FLAME world coordinates, c2w_cv 4 x 4 OpenCV camera-to-world, K 4 x 4 intrinsics of the 512 px render,
    box = (x1, y1, x2, y2) int crop box in the original image. Returns V (n, 3) as documented in the module docstring
    and the camera depth Xc_z (n,). Pure numpy."""
    w2c = np.linalg.inv(c2w_cv)
    Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * Xc[:, 0] / Xc[:, 2] + cx
    v = fy * Xc[:, 1] / Xc[:, 2] + cy
    x1, y1, x2, y2 = [float(b) for b in box]
    w, h = x2 - x1, y2 - y1
    zmed = np.median(Xc[:, 2])
    f_orig = fx * w / RENDER
    z = -(Xc[:, 2] - zmed) * f_orig / zmed
    return np.c_[x1 + u * w / RENDER, y1 + v * h / RENDER, z], Xc[:, 2]


def main():
    import torch
    from omegaconf import OmegaConf
    REPO = os.environ.get("LAM_REPO", os.path.expanduser("~/mriface/repos/LAM"))
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
    from lam.models import ModelLAM
    from lam.runners.infer.head_utils import prepare_motion_seqs, preprocess_image
    import tools.flame_tracking_single_image as fts
    from safetensors.torch import load_file

    cfg = OmegaConf.load(CONFIG)
    source_size, render_size = cfg.dataset.source_image_res, cfg.dataset.render_image.high
    assert render_size == RENDER, render_size
    model = ModelLAM(**cfg.model)
    ckpt = load_file(os.path.join(MODEL_NAME, "model.safetensors"), device="cpu")
    sd = model.state_dict()
    for k, v in ckpt.items():  # as app_lam._build_model: strict on shapes, report anything ignored
        if k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v)
        else:
            print("WARN ignored checkpoint tensor", k, tuple(v.shape), flush=True)
    model.to("cuda").eval()

    # record the crop box of LAM's own expand_bbox (the tracker keeps it internal)
    boxes = []
    orig_expand = fts.expand_bbox

    def recording_expand(bbox, scale=1.1):
        r = orig_expand(bbox, scale)
        boxes.append(r.long().reshape(-1)[:4].cpu().numpy().copy())
        return r
    fts.expand_bbox = recording_expand

    bundle_arg, sys.argv = sys.argv[1], sys.argv[:1]  # the tracker's own argparse would reject the BUNDLE argument
    tracker = fts.FlameTrackingSingleImage(
        output_dir="output/tracking_unused",
        alignment_model_path="./model_zoo/flame_tracking_models/68_keypoints_model.pkl",
        vgghead_model_path="./model_zoo/flame_tracking_models/vgghead/vgg_heads_l.trcd",
        human_matting_path="./model_zoo/flame_tracking_models/matting/stylematte_synth.pt",
        facebox_model_path="./model_zoo/flame_tracking_models/FaceBoxesV2.pth",
        detect_iris_landmarks=False)
    sys.argv = [sys.argv[0], bundle_arg]
    dbg = os.environ.get("LAM_DEBUG_DIR")

    def fn(png, lm68, f_px, size):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        work = tempfile.mkdtemp(prefix="lam_")
        try:
            # fresh tracker folders per view (the tracker globs the latest run folder)
            tracker.output_dir = work
            tracker.output_preprocess = os.path.join(work, "preprocess")
            tracker.output_tracking = os.path.join(work, "tracking")
            tracker.output_export = os.path.join(work, "export")
            image_raw = os.path.join(work, "raw.png")
            from PIL import Image
            with Image.open(png).convert("RGB") as im:
                assert im.size == (size, size), im.size
                im.save(image_raw)
            boxes.clear()
            if tracker.preprocess(image_raw) != 0 or not boxes:
                return None
            rc = tracker.optimize()
            assert rc == 0, "optimize"
            rc, out_dir = tracker.export()
            assert rc == 0, "export"
            box = boxes[-1]
            image_path = os.path.join(out_dir, "images/00000_00.png")
            mask_path = os.path.join(out_dir, "fg_masks/00000_00.png")
            image, _, _, shape_param = preprocess_image(
                image_path, mask_path=mask_path, intr=None, pad_ratio=0, bg_color=1., max_tgt_size=None,
                aspect_standard=1.0, enlarge_ratio=[1.0, 1.0], render_tgt_size=source_size, multiply=14,
                need_mask=True, get_shape_param=True)
            motion = prepare_motion_seqs(
                os.path.join(out_dir, "flame_param"), None, save_root=work, fps=30, bg_color=1.,
                aspect_standard=1.0, enlarge_ratio=[1.0, 1.0], render_image_res=render_size, multiply=16,
                need_mask=False, vis_motion=False, shape_param=shape_param, test_sample=False, cross_id=False,
                src_driven=["", ""])
            motion["flame_params"]["betas"] = shape_param.unsqueeze(0)
            fp = {k: v.to("cuda") for k, v in motion["flame_params"].items()}
            c2w = motion["render_c2ws"].to("cuda")
            intr = motion["render_intrs"].to("cuda")
            assert abs(float(intr[0, 0, 0, 2]) * 2 - RENDER) < 1e-3, "render size is not 512"
            with torch.no_grad():
                res = model.infer_single_view(
                    image.unsqueeze(0).to("cuda", torch.float32), None, None, render_c2ws=c2w, render_intrs=intr,
                    render_bg_colors=motion["render_bg_colors"].to("cuda"), flame_params=fp)
                gs = res["3dgs"]
                while isinstance(gs, (list, tuple)):  # nested [view][batch][view] lists, one view and one batch here
                    assert len(gs) == 1, len(gs)
                    gs = gs[0]
                xyz = gs.xyz.float().cpu().numpy()
                op = gs.opacity.float().reshape(-1).cpu().numpy()
                # FLAME-only products: tracked-shape landmarks and the zero-shape (mean) head, input pose/expression
                fm = model.renderer.flame_model
                kw = dict(expr=fp["expr"][:, 0], rotation=fp["rotation"][:, 0], neck=fp["neck_pose"][:, 0],
                          jaw=fp["jaw_pose"][:, 0], eyes=fp["eyes_pose"][:, 0], translation=fp["translation"][:, 0],
                          zero_centered_at_root_node=False, static_offset=None)
                tracked = fm.animation_forward(v_cano=fm.get_cano_verts(fp["betas"]), shape=fp["betas"],
                                               return_landmarks=True, **kw)
                zero = torch.zeros_like(fp["betas"])
                mean = fm.animation_forward(v_cano=fm.get_cano_verts(zero), shape=zero, return_landmarks=False, **kw)
            c2w_np = c2w[0, 0].cpu().numpy().astype(np.float64)
            K = intr[0, 0].cpu().numpy().astype(np.float64)
            keep = op >= OPACITY_MIN
            # geometry rule (HANDOFF 2026-11-08): V = ALL Gaussian centres of the head representation, no opacity
            # threshold; every one of the 20,018 is a subdivided-FLAME-head vertex offset (head, neck, scalp; no
            # shoulders, no background Gaussians), so nothing needs excluding. V_op05 keeps the former rule.
            assert len(xyz) == fm.vertex_num_upsampled == 20018, len(xyz)
            V, _ = project_to_original(xyz.astype(np.float64), c2w_np, K, box)
            Vop, _ = project_to_original(xyz[keep].astype(np.float64), c2w_np, K, box) if keep.sum() >= 2 else (np.zeros((0, 3)), 0)
            Vm, _ = project_to_original(mean["animated"][0].float().cpu().numpy().astype(np.float64), c2w_np, K, box)
            lmk, _ = project_to_original(tracked["landmarks"][0, :68].float().cpu().numpy().astype(np.float64),
                                         c2w_np, K, box)
            if dbg:
                os.makedirs(dbg, exist_ok=True)
                name = os.path.splitext(os.path.basename(png))[0]
                m = res["comp_mask"][0, :, :, 0].float().cpu().numpy()
                rgb = res["comp_rgb"][0].float().cpu().numpy()
                np.savez_compressed(os.path.join(dbg, name + "_render.npz"), mask=m.astype(np.float16),
                                    rgb=(np.clip(rgb, 0, 1) * 255).astype(np.uint8), box=box, c2w=c2w_np, K=K)
            return {"V": V, "V_op05": Vop, "V_mean": Vm, "lmk68_px": lmk[:, :2], "crop_box": box, "n_gaussians": [keep.sum(), len(op)]}
        finally:
            shutil.rmtree(work, ignore_errors=True)

    run_views(sys.argv[1], "lam", "LAM-20K step_045500 (lam-20k-8gpu.yaml)", fn)


if __name__ == "__main__":
    main()
