"""Real photos of a person as evaluation views of that person's MRI scan (Case A: the Case A participant's own photos and MRI).

Usage (registration-env): python photo_views.py RENDER_SCAN OUT_SCAN PHOTO [PHOTO ...]
RENDER_SCAN: output of render_grid.py for the person's T1 (mesh.npz with the head frame).
OUT_SCAN gets mesh.npz (copied), views/photo_<k>.png (each photo resized to the render size; k = 1..n in argument
order, no file names or dates are kept), views/photo_<k>.npz (the frontal render camera plus img_A) and meta.json.

The true camera of a photo is unknown. img_A is the 2D similarity (Umeyama, no reflection) that maps MediaPipe eye
and nose landmarks of the photo onto the same landmarks of the frontal MRI render; evaluate.py maps a method's
photo-space vertices through it and then places them as on the frontal render. Only level C (similarity ICP to the
MRI skin) is meaningful for photos; the placement only has to start ICP inside its basin. Mouth and chin landmarks
are left out of the fit on purpose: expression (smile, open mouth) moves them; eyes and nose bridge move least.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mrirender as mr  # noqa: E402

REF_DIST_MM = 600.0  # as render_grid.frontal_landmarks
# eye corners, upper/lower lids (both eyes), nose bridge, nose tip, nostril wings (MediaPipe face mesh)
FIT_IDX = mr.EYE_R_IDX + mr.EYE_L_IDX + [6, 168, 197, 195, mr.NOSE_TIP, 98, 327]


def similarity_2d(src, dst):
    """Least-squares 2D similarity src -> dst without reflection. Returns A (2 x 3), scale, rms residual (px)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    t = md - s * R @ ms
    A = np.c_[s * R, t]
    res = float(np.sqrt((((src @ A[:, :2].T + A[:, 2]) - dst) ** 2).sum(1).mean()))
    return A, s, res


def main():
    from PIL import Image
    import render_grid
    rscan, out, photos = sys.argv[1], sys.argv[2], sys.argv[3:]
    meta_r = json.load(open(os.path.join(rscan, "meta.json")))
    size = int(meta_r["size"])
    vdir = os.path.join(out, "views")
    os.makedirs(vdir, exist_ok=True)
    shutil.copy2(os.path.join(rscan, "mesh.npz"), os.path.join(out, "mesh.npz"))
    # frontal reference render at the distance render_grid uses for the head frame (MediaPipe finds the face there;
    # on the close 120 px eye-mouth grid view of a coarse thick-slice mesh it may not)
    mesh = np.load(os.path.join(out, "mesh.npz"))
    v, fc = mesh["v_world"].astype(np.float64), mesh["faces"]
    f = mr.f_px(50.0, size)
    R, t = mr.camera_in_world(mesh["o"], mesh["H"], 0, 0, REF_DIST_MM)
    img, depth, tri, vis = mr.render(v, fc, mr.vertex_normals(v, fc), R, t, f, size)
    Image.fromarray(img).save(os.path.join(out, "_frontal_ref.png"))
    cam = dict(R=R, t=t, f=f, size=size, depth=np.where(np.isfinite(depth), depth, 0).astype(np.float32),
               tri=tri.astype(np.int32), visible=np.packbits(vis))
    fv = {"f_equiv_mm": 50.0, "f_px": f, "dist_mm": REF_DIST_MM}
    names = [f"photo_{k + 1}" for k in range(len(photos))]
    for p, n in zip(photos, names):
        im = Image.open(p).convert("RGB")
        if im.size[0] != im.size[1]:
            raise ValueError(f"{n}: photo crop is not square {im.size}")
        im.resize((size, size), Image.LANCZOS).save(os.path.join(vdir, n + ".png"))
    imgs = [os.path.join(out, "_frontal_ref.png")] + [os.path.join(vdir, n + ".png") for n in names]
    L2, st, P = render_grid.landmarks(imgs, out)
    if st[0] != "ok":
        raise RuntimeError(f"no face on the frontal render ({st[0]})")
    views, fits = [], {}
    for k, n in enumerate(names, start=1):
        if st[k] != "ok":
            fits[n] = {"status": str(st[k])}
            continue
        A, s, res = similarity_2d(L2[k][FIT_IDX].astype(np.float64), L2[0][FIT_IDX].astype(np.float64))
        np.savez_compressed(os.path.join(vdir, n + ".npz"), **cam, img_A=A)
        views.append({"name": n, "kind": "photo", "yaw": 0, "pitch": 0, "f_equiv_mm": fv["f_equiv_mm"],
                      "f_px": fv["f_px"], "dist_mm": fv["dist_mm"],
                      "photo_pose_deg": [round(float(x), 1) for x in P[k]]})
        fits[n] = {"status": "ok", "scale": round(s, 3), "rms_px": round(res, 2),
                   "pose_deg": [round(float(x), 1) for x in P[k]]}
    for f in ("_lm_in.json", "_lm_out.npz"):  # temporary files of the landmark call (absolute local paths)
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    json.dump({**{k: meta_r[k] for k in ("t1", "size", "target_px", "eye_mouth_mm", "n_vertices", "n_faces",
                                         "mesh_qc")},
               "render_views": "real photos, placed on a frontal 50 mm-equivalent render at 600 mm by a 2D similarity on eye and nose landmarks",
               "photo_fits": fits, "views": views}, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(fits))


if __name__ == "__main__":
    main()
