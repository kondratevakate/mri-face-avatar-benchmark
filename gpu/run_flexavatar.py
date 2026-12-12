"""FlexAvatar (Kirschstein, Giebenhain, Niessner, CVPR 2026, arXiv 2512.15599) on every view (env: flexavatar;
repo: $FLEX_REPO, default ~/mriface/repos/flexavatar, with the Pixel3DMM tracker from easy-pixel3dmm; official weights
models/FLEX-1/checkpoints/ckpt-900k.pt).

Pipeline = the repo's own scripts (track_pixel3dmm_itw.py + render_example.py), untouched, one view at a time, seed 0:
  1. Pixel3DMM tracking of the single image (its own crop, MICA shape, FLAME fit): head pose [R|t] and neck joint
     transform, FLAME expression / jaw / neck / eyes / eyelids, camera (focal, principal point, base pose) for the
     Pixel3DMM 512 px crop of the image.
  2. InTheWildDataAdapter: crops the ORIGINAL image around the Pixel3DMM crop box enlarged by 10 % on each side
     (white padding outside the image), resizes to 512 px, MODNet matting onto white, DINOv2 features. The input camera
     is expressed in head-centric FLAME space (cam2flame = (flame2world J1)^-1 cam2world, J1 = neck joint transform).
  3. FlexAvatar FLEX-1 default config: encoder avatar code, then the default fitting stage (FittingConfig: 200 steps).
  4. Self-reenactment: the Gaussians are created with the INPUT's own tracked expression code (the fitted expression
     offsets are not applied, render_example does not return them), so the output is the reconstructed input state.
V = ALL Gaussian centres of the head avatar (no opacity threshold), in head-centric FLAME space. V_op05 = the subset
with opacity >= 0.5.
Camera / crop convention used here (the method's OWN camera, nothing re-estimated):
  Xc = inv(cam2flame_cv) X (OpenCV, x right, y down, z forward), u = fx Xc_x / Xc_z + cx, v = fy Xc_y / Xc_z + cy in the
  512 px input frame of step 2 (fx, cx from the adapter's intrinsics, the same ones the model receives);
  original px  x = left + u * w / 512,  y = top + v * h / 512 with the crop rectangle of InTheWildDataAdapter.load_image
  recomputed from crop_ymin_ymax_xmin_xmax.npy by the identical arithmetic (offset = int(0.1 (ymax - ymin)), top
  padding, no bottom padding, i.e. the rectangle is clipped at the image bottom and then resized to 512 x 512);
  z = -(Xc_z - median Xc_z) * f_orig / median Xc_z with f_orig = fx * w / 512 (same px scale as x, y, positive toward
  the viewer). Pixel convention: u, v are taken as corner-origin coordinates (a 0.5 px offset in the 512 frame is
  below 0.5 original px and is not modelled).
V_mean ("meanface" control): the Pixel3DMM FLAME head with ZERO shape and the input's tracked expression, jaw, neck, eyes,
  eyelids, put into head space with the TRACKED neck joint transform (x_head = J1^-1 v), same camera and mapping.
lmk68_px: first 68 landmarks of the tracked FLAME (Pixel3DMM FLAME landmark embedding, tracked shape), head space ->
  same camera and mapping, original px.
Failure: tracking/runtime error -> error:<Exception> via common.run_views; no tracked frame -> no_face.
Usage: python run_flexavatar.py BUNDLE   (FLEX_DEBUG_DIR=<dir> additionally saves the crop box and cameras per view)
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import run_views  # noqa: E402

# Pixel3DMM does `from run_mica import main_mica` (its own scripts/run_mica.py); gpu/run_mica.py would shadow it.
_here = os.path.abspath(os.path.dirname(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

RENDER = 512
OPACITY_MIN = 0.5
SEED = 0
ENLARGE = 0.1  # flexavatar.data_adapter.in_the_wild_data_adapter.ITW_ENLARGE_FACTOR
PERSON = "v"
WORK = os.path.expanduser(os.environ.get("FLEX_WORK", "~/mriface/flexwork"))
os.environ["FLEXAVATAR_INPUTS_PATH"] = f"{WORK}/inputs"
os.environ["FLEXAVATAR_PIXEL3DMM_PROCESSING_PATH"] = f"{WORK}/pixel3dmm_processing"
os.environ["FLEXAVATAR_AVATAR_CODE_PATH"] = f"{WORK}/avatar_codes"


def crop_rect(crop_params, img_h, img_w):
    """Rectangle (left, top, w, h) in ORIGINAL px that InTheWildDataAdapter.load_image resizes to 512 x 512
    (same arithmetic; padding outside the image is white, no bottom padding)."""
    ymin, ymax, xmin, xmax = [int(c) for c in crop_params]
    offset = int((ymax - ymin) * ENLARGE)
    extend_bottom = max(0, offset - (img_h - ymax))
    offset_top = offset + extend_bottom
    offset_bottom = 2 * offset - offset_top
    top = ymin - offset_top
    bottom = min(ymax + offset_bottom, img_h)
    left = xmin - offset
    right = xmax + offset
    return left, top, right - left, bottom - top


def project_to_original(X, cam2flame_cv, K, rect):
    """X (n, 3) head-space points, cam2flame_cv 4 x 4 OpenCV camera-to-head, K 3 x 3 (512 px frame), rect = (left, top, w, h).
    Returns V (n, 3) as in the module docstring and camera depth Xc_z (n,). Pure numpy."""
    w2c = np.linalg.inv(cam2flame_cv)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * Xc[:, 0] / Xc[:, 2] + cx
    v = fy * Xc[:, 1] / Xc[:, 2] + cy
    left, top, w, h = [float(r) for r in rect]
    zmed = np.median(Xc[:, 2])
    f_orig = fx * w / RENDER
    z = -(Xc[:, 2] - zmed) * f_orig / zmed
    return np.c_[left + u * w / RENDER, top + v * h / RENDER, z], Xc[:, 2]


def main():
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    REPO = os.environ.get("FLEX_REPO", os.path.expanduser("~/mriface/repos/flexavatar"))
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "src"))
    from elias.util import save_img
    from gaussian_splatting.arguments import PipelineParams2  # noqa: F401 - import check only
    from pixel3dmm import env_paths
    from pixel3dmm.scripts.run_pixel3dmm import main as run_pixel3dmm
    from pixel3dmm.tracking.flame.FLAME import FLAME
    from flexavatar.data_adapter.example_data import create_example_batch
    from flexavatar.data_adapter.in_the_wild_data_adapter import InTheWildDataAdapter
    from flexavatar.model.flexavatar_preprocessor import FlexAvatarPreprocessor
    from flexavatar.model.inversion import FittingManager, FittingConfig
    from flexavatar.model_manager.flexavatar_model_manager import FlexAvatarModelManager
    from pixel3dmm.utils.utils_3d import rotation_6d_to_matrix, matrix_to_rotation_6d  # as tracker.py

    device = torch.device("cuda")
    model_manager = FlexAvatarModelManager("FLEX-1")
    dataset_config = model_manager.load_dataset_config()
    model = model_manager.load_checkpoint(900)
    model.to(device)
    preprocessor = FlexAvatarPreprocessor(dataset_config)
    cfg_tracker = OmegaConf.load(f"{env_paths.PACKAGE_ROOT}/configs/tracking.yaml")
    flame = FLAME(cfg_tracker).to(device)
    # built once: SAMLoss() calls hydra.initialize(), which raises when constructed a second time in one process
    fitting_manager = FittingManager(model, FittingConfig(steps=200))
    dbg = os.environ.get("FLEX_DEBUG_DIR")

    def fn(png, lm68, f_px, size):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        shutil.rmtree(WORK, ignore_errors=True)
        os.makedirs(f"{WORK}/inputs/itw", exist_ok=True)
        try:
            with Image.open(png).convert("RGB") as im:
                assert im.size == (size, size), im.size
                im.save(f"{WORK}/inputs/itw/{PERSON}.png")
            # --- Pixel3DMM tracking, as scripts/track_pixel3dmm_itw.py does for one image ---
            proc, trk = f"{WORK}/pixel3dmm_processing/processing/itw", f"{WORK}/pixel3dmm_processing/tracking/itw"
            adapter = InTheWildDataAdapter(PERSON)
            jpg = f"{WORK}/pixel3dmm_processing/processing/input/itw/{PERSON}/{PERSON}.jpg"
            os.makedirs(os.path.dirname(jpg), exist_ok=True)
            from elias.util import load_img
            save_img(load_img(adapter.get_image_path(PERSON))[..., :3], jpg)
            run_pixel3dmm(jpg, proc, trk, cleanup=True, is_discontinuous=False)
            frame_file = f"{trk}/{PERSON}/tracking_nV1_noPho_uv2000.0_n1000.0/checkpoint/00000.frame"
            if not os.path.exists(frame_file):
                return None
            adapter = InTheWildDataAdapter(PERSON, expression_code_config=dataset_config.expression_code_config)
            crop_params = np.load(adapter._get_crop_params_path())
            rect = crop_rect(crop_params, size, size)
            # --- batch exactly as render_example.py (n_input_frames = 1) ---
            batch = create_example_batch(adapter, PERSON, n_frames=1).to(device)
            batch = preprocessor.process(batch)
            cam2flame = np.asarray(batch.input_cam2worlds[0][0], dtype=np.float64)
            K = np.asarray(batch.input_intrinsics[0][0], dtype=np.float64) * RENDER  # model receives K / 512
            K[2, 2] = 1.0
            ex_code = batch.input_expression_codes.to(device)  # [1, 1, 135]: self-reenactment
            # --- default fitting stage, then the Gaussians at the input expression ---
            avatar_code, _, _ = fitting_manager.run_inversion(batch)
            with torch.no_grad():
                out = model.create_gaussian_models(batch.input_images, batch.features, batch.input_cam2worlds,
                                                   batch.input_intrinsics, expression_codes=ex_code,
                                                   dataset_ids=batch.dataset_ids, cached_internal_representations=avatar_code)
                gm = out.gaussian_models[0][0]
                xyz = gm.get_xyz.detach().float().cpu().numpy().astype(np.float64)
                op = gm.get_opacity.detach().float().reshape(-1).cpu().numpy()
                # --- FLAME products from the tracked parameters (same call as Tracker.opt_pre) ---
                tr = torch.load(frame_file, weights_only=False)
                fl = {k: torch.from_numpy(np.asarray(v)).float().to(device) for k, v in tr["flame"].items()
                      if k in ("shape", "exp", "eyes", "eyelids", "jaw", "neck", "R")}
                R_base = torch.from_numpy(tr["camera"]["R_base_0"]).float().to(device)
                lmk_shift = matrix_to_rotation_6d(torch.inverse(rotation_6d_to_matrix(fl["R"])))
                kw = dict(cameras=torch.inverse(R_base[:1]), expression_params=fl["exp"], eye_pose_params=fl["eyes"],
                          jaw_pose_params=fl["jaw"], neck_pose_params=fl["neck"], eyelid_params=fl["eyelids"],
                          rot_params_lmk_shift=lmk_shift)
                v_t, lmk_t, _, _, _ = flame(shape_params=fl["shape"][:1], **kw)
                v_m, _, _, _, _ = flame(shape_params=torch.zeros_like(fl["shape"][:1]), **kw)
            J1_inv = np.linalg.inv(np.asarray(tr["joint_transforms"][0, 1], dtype=np.float64))

            def to_head(p):
                p = p[0].float().cpu().numpy().astype(np.float64)
                return p @ J1_inv[:3, :3].T + J1_inv[:3, 3]

            keep = op >= OPACITY_MIN
            V, _ = project_to_original(xyz, cam2flame, K, rect)
            Vop, _ = project_to_original(xyz[keep], cam2flame, K, rect) if keep.sum() >= 2 else (np.zeros((0, 3)), 0)
            Vm, _ = project_to_original(to_head(v_m), cam2flame, K, rect)
            lmk, _ = project_to_original(to_head(lmk_t)[:68], cam2flame, K, rect)
            if dbg:
                os.makedirs(dbg, exist_ok=True)
                name = os.path.splitext(os.path.basename(png))[0]
                np.savez_compressed(os.path.join(dbg, name + "_dbg.npz"), rect=np.array(rect), crop=crop_params,
                                    cam2flame=cam2flame, K=K, J1=np.linalg.inv(J1_inv))
            return {"V": V, "V_op05": Vop, "V_mean": Vm, "lmk68_px": lmk[:, :2], "crop_box": np.array(rect, np.float32),
                    "n_gaussians": [keep.sum(), len(op)]}
        finally:
            shutil.rmtree(WORK, ignore_errors=True)

    run_views(sys.argv[1], "flexavatar", "FlexAvatar FLEX-1 ckpt-900k (default config, fitting 200 steps)", fn)


if __name__ == "__main__":
    main()
