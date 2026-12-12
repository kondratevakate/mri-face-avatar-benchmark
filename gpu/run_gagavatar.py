"""GAGAvatar on every view (env: GAGAvatar; repo: $GAG_REPO, default ~/mriface/repos/GAGAvatar, run from it).


Protocol (fixed): official GAGAvatar.pt, default config, its own VGGHead crop + EMICA/optim FLAME tracking
(CoreEngine.track_image, focal 12), seed 0, no retries. Self-reenactment: driver = the input view itself
(DriverData with feature_data = driver_data), so the avatar is driven at the input expression and pose.
V (protocol change 2026-11-08) = all 5023 FLAME-anchored head Gaussian centres, no opacity filter, image-plane layers excluded.
V_op05 (sensitivity, only written when >= 50 points) = centres with opacity >= 0.5 over head + two 296x296 image-plane layers.

Camera (gagavatar/libs/utils_renderer.py): transform_matrix T = [R|t] (3x4), 3DGS row-vector convention with the
x and y columns negated, i.e. p_cam = diag(-1,-1,1) (R^T p + t); perspective with focal 12 in NDC (tan(fov/2)=1/12),
512 x 512 crop, pixel u = ((12 x/z + 1) * 512 - 1) / 2 (pixel centres at integers), same for v with y.
Crop: bbox from VGGHead, expand_bbox(scale 1.65).long(), crop, resize to 512 (CoreEngine.crop_image, re-implemented
below only to keep the bbox, which track_image discards). Crop -> original pixels: with corner coordinates
uc = u + 0.5, x_orig = left + uc * w/512, y_orig = top + vc * h/512 (w, h = bbox size; square by construction).
Depth: s = w/512 original px per crop px, f_orig = 12 * 256 * s; z_px = -(Z - median Z) * f_orig / median Z
(positive toward the viewer, same px scale as x, y at the median depth). Only z differences are used downstream.
V_mean: FLAME with zero shape code and the same expression, pose, eye pose and camera (identity-free template).
lmk68_px: first 68 landmarks of the tracker's FLAME (its own landmark embedding) through the same camera and crop.
Usage: python run_gagavatar.py BUNDLE
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import run_views  # noqa: E402

FOCAL, CROP, OPACITY_MIN, N_HEAD = 12.0, 512, 0.5, 5023


def project(P, T, bbox):
    """P (n,3) world points, T (3,4) numpy, bbox = (left, top, w, h) of the crop in original px -> (n,3) V."""
    R, t = T[:, :3], T[:, 3]
    pc = P @ R + t                      # = (R^T p + t) for row vectors
    pc[:, :2] *= -1.0
    z = pc[:, 2]
    u = ((FOCAL * pc[:, 0] / z + 1) * CROP - 1) / 2
    v = ((FOCAL * pc[:, 1] / z + 1) * CROP - 1) / 2
    left, top, w, h = bbox
    x = left + (u + 0.5) * w / CROP
    y = top + (v + 0.5) * h / CROP
    s = w / CROP
    zpx = -(z - np.median(z)) * (FOCAL * (CROP / 2) * s) / np.median(z)
    return np.c_[x, y, zpx], z


def main():
    import torch
    import torchvision
    from torch.utils.data import default_collate
    repo = os.environ.get("GAG_REPO", os.path.expanduser("~/mriface/repos/GAGAvatar"))
    sys.path.insert(0, repo)
    os.chdir(repo)
    from gagavatar.data import DriverData
    from gagavatar.libs.GAGAvatar_track.engines import CoreEngine
    from gagavatar.libs.GAGAvatar_track.engines.engine_core import expand_bbox
    from gagavatar.libs.flame_model import FLAMEModel
    from inference import load_runtime, move_to_device
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda"
    runtime = load_runtime("./assets/GAGAvatar.pt", dev)
    model = runtime.model
    engine = CoreEngine(focal_length=FOCAL, device=dev)
    flame_lmk = FLAMEModel(n_shape=300, n_exp=100, scale=5.0)  # tracker's own FLAME incl. landmark embedding
    flame_lmk = flame_lmk.to(dev) if hasattr(flame_lmk, "to") else flame_lmk
    box = {}

    def crop_image(inp_image):  # identical to CoreEngine.crop_image, but remembers the box
        _, bb, _ = engine.vgghead_encoder(inp_image, "online_track", only_vgghead=True)
        box["bbox"] = None if bb is None else expand_bbox(bb, scale=1.65).long().cpu()
        if bb is None:
            return None
        b = box["bbox"]
        crop = torchvision.transforms.functional.crop(inp_image, top=b[1], left=b[0], height=b[3] - b[1], width=b[2] - b[0])
        return torchvision.transforms.functional.resize(crop, (CROP, CROP), antialias=True)

    engine.crop_image = crop_image

    def fn(png, lm68, f_px, size):
        img = torchvision.io.read_image(png, mode=torchvision.io.ImageReadMode.RGB).float()
        box.clear()
        crop_image(img)
        if box["bbox"] is None:
            return None  # no_face
        res = engine.track_image([img], ["view"])
        if res is None:
            return None
        feat = res["view"]
        for k in list(feat):
            if isinstance(feat[k], np.ndarray):
                feat[k] = torch.tensor(feat[k])
        b = box["bbox"].numpy().astype(np.float64)
        bbox = (b[0], b[1], b[2] - b[0], b[3] - b[1])
        ds = DriverData({"view": feat}, feat, runtime.config.point_plane_size)
        batch = move_to_device(default_collate([ds[0]]), dev)
        if hasattr(model, "_gs_params"):
            del model._gs_params  # forward_gaussians caches the first avatar; never reuse across views
        with torch.no_grad():
            model.forward_expression(batch)           # the one render, as a user would run it
            gs = model.forward_gaussians(batch)
            T = batch["t_transform"][0].cpu().numpy().astype(np.float64)
            xyz = gs["xyz"][0].cpu().numpy().astype(np.float64)
            keep = gs["opacities"][0, :, 0].cpu().numpy() >= OPACITY_MIN
            V, _ = project(xyz[:N_HEAD], T, bbox)  # main: all FLAME-anchored head Gaussian centres, no opacity filter
            Vo, _ = project(xyz[keep], T, bbox)    # sensitivity: opacity >= 0.5, head + image-plane layers
            f = lambda k: feat[k][None].float().to(dev)  # noqa: E731
            mean = flame_lmk(shape_params=torch.zeros_like(f("shapecode")), expression_params=f("expcode"),
                             pose_params=f("posecode"), eye_pose_params=f("eyecode"))
            mean = (mean[0] if isinstance(mean, tuple) else mean)[0].cpu().numpy().astype(np.float64)
            _, lmk = flame_lmk(shape_params=f("shapecode"), expression_params=f("expcode"),
                               pose_params=f("posecode"), eye_pose_params=f("eyecode"))
            lmk = lmk[0, :68].cpu().numpy().astype(np.float64)
        Vm, _ = project(mean, T, bbox)
        Vl, _ = project(lmk, T, bbox)
        out = {"V": V, "V_mean": Vm, "lmk68_px": Vl[:, :2], "n_gaussians": np.array([keep.sum()]),
                "crop_bbox": np.array(bbox)}
        if len(Vo) >= 50:
            out["V_op05"] = Vo
        return out

    run_views(sys.argv[1], "gagavatar", "GAGAvatar official GAGAvatar.pt, self-reenactment", fn)


if __name__ == "__main__":
    main()
