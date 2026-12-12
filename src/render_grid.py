"""Render one T1 scan's outer head surface under a known-camera grid (yaw x pitch at 50 mm-equivalent) and a
frontal dolly-zoom (focal length and distance changed together so the eye-to-mouth distance stays TARGET_PX).

Usage (registration-env): python render_grid.py T1 OUT_DIR MESH_CONFIG   (a key of mrirender.MESH_CONFIGS)
Writes to OUT_DIR (private, face-reconstructable): mesh.npz (head-frame mesh), views/*.png, views/*.npz (camera,
depth, triangle ids), meta.json, qc_sheet.png. Prints only aggregate status lines.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mrirender as mr  # noqa: E402

FACE_PY = os.environ.get("FACE_PY", "FACE_PY_NOT_SET")
SIZE = 512
TARGET_PX = 120.0  # eye-centre to mouth-centre distance in the image
YAWS = [-60, -45, -30, -15, 0, 15, 30, 45, 60]
PITCHES = [-30, -15, 0, 15, 30]
GRID_F = 50.0
DOLLY_F = [24.0, 35.0, 50.0, 85.0, 135.0]


def landmarks(paths, work):
    js, out = os.path.join(work, "_lm_in.json"), os.path.join(work, "_lm_out.npz")
    json.dump(paths, open(js, "w", encoding="utf-8"))
    r = subprocess.run([FACE_PY, "-I", os.path.join(os.path.dirname(__file__), "mp_landmarks.py"), js, out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("mediapipe landmarks failed: " + r.stderr[-2000:])
    z = np.load(out)
    return z["L"], z["status"], z["P"]


def lift(L2, depth, R, t, f):
    """Back-project 2D landmarks through the depth buffer (nearest finite depth within 3 px)."""
    c = (SIZE / 2.0, SIZE / 2.0)
    zs = np.empty(len(L2))
    for i, (u, v) in enumerate(L2):
        x, y = int(np.clip(u, 0, SIZE - 1)), int(np.clip(v, 0, SIZE - 1))
        win = depth[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
        fin = win[np.isfinite(win)]
        zs[i] = fin.min() if fin.size else np.nan
    return mr.backproject(L2, zs, R, t, f, c)


def frontal_landmarks(v, fc, nrm, o, H, dist, f, work, tag):
    R, t = mr.camera_in_world(o, H, 0, 0, dist)
    img, depth, _, _ = mr.render(v, fc, nrm, R, t, f, SIZE)
    p = os.path.join(work, f"_{tag}.png")
    from PIL import Image
    Image.fromarray(img).save(p)
    L2, st, _ = landmarks([p], work)
    if st[0] != "ok":
        raise RuntimeError(f"no face found on the {tag} frontal render ({st[0]})")
    L3 = lift(L2[0], depth, R, t, f)
    need = mr.EYE_L_IDX + mr.EYE_R_IDX + mr.MOUTH_IDX + [mr.NOSE_TIP, mr.CHIN]
    if np.isnan(L3[need]).any():
        raise RuntimeError(f"frame landmarks fall off the surface on the {tag} render")
    n_off = int(np.isnan(L3).any(1).sum())
    if n_off > 10:
        raise RuntimeError(f"{n_off} landmarks fall off the surface on the {tag} render")
    return L3


# Provisional head rotations (pitch, roll in degrees, head-frame axes) tried in order when MediaPipe finds no face on
# the RAS-aligned init render (a head pitched or rolled in the scanner). (0, 0) first, so scans that rendered before
# keep exactly the same frame.
INIT_TILTS = [(0, 0), (10, 0), (-10, 0), (20, 0), (-20, 0), (30, 0), (-30, 0), (0, 10), (0, -10), (0, 20),
              (0, -20), (15, 15), (15, -15), (-15, 15), (-15, -15)]


def tilted(H0, pitch, roll):
    """H0 rotated by pitch about its x axis, then roll about its z axis (rows stay the rotated axes in world)."""
    a, b = np.radians(pitch), np.radians(roll)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return rz @ rx @ H0


def find_frame(try_landmarks, o0, H0, tilts=INIT_TILTS):
    """Head-frame landmarks with a recorded source. try_landmarks(o, H, tag) returns L3 or raises RuntimeError.
    For each provisional tilt: init render; on success, refine on a true frontal view; if only the refine step fails
    (frame landmarks off the surface), the init landmarks define the frame. Raises if no tilt gives a face."""
    errors = []
    for pitch, roll in tilts:
        try:
            L3 = try_landmarks(o0, tilted(H0, pitch, roll), "init")
        except RuntimeError as e:
            errors.append(f"tilt {pitch},{roll}: {e}")
            continue
        o, H = mr.head_frame(L3)
        try:
            return try_landmarks(o, H, "refine"), {"init_tilt_deg": [pitch, roll], "refine": True}
        except RuntimeError as e:
            return L3, {"init_tilt_deg": [pitch, roll], "refine": False, "refine_error": str(e)}
    raise RuntimeError("no usable frontal frame; " + " | ".join(errors[-3:]))


def view_name(kind, yaw, pitch, fe):
    return f"{kind}_y{yaw:+04d}_p{pitch:+03d}_f{int(fe):03d}"


def select_views(pattern):
    """All grid and dolly views, or only those whose name matches the regex `pattern` (RENDER_VIEWS). A subset keeps
    the cameras of the full grid, so a view of the same name is the same camera in every run."""
    views = [("grid", y, p, GRID_F) for p in PITCHES for y in YAWS] + [("dolly", 0, 0, fe) for fe in DOLLY_F]
    if pattern:
        import re
        views = [v for v in views if re.search(pattern, view_name(*v))]
        if not views:
            raise SystemExit(f"RENDER_VIEWS={pattern!r} matches no view")
    return views


def main():
    t1, out, mesh_config = sys.argv[1], sys.argv[2], sys.argv[3]
    vdir = os.path.join(out, "views")
    os.makedirs(vdir, exist_ok=True)
    mesh_qc = {}
    v, fc = mr.head_mesh(t1, mesh_config, qc=mesh_qc)
    nrm = mr.vertex_normals(v, fc)
    # provisional frame: RAS axes, aimed at the anterior-most 4 cm of the head
    front = v[v[:, 1] > v[:, 1].max() - 40]
    o0 = np.array([front[:, 0].mean(), v[:, 1].max() - 70, front[:, 2].mean()])
    H0 = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    f50 = mr.f_px(GRID_F, SIZE)
    L3, frame_source = find_frame(lambda o, H, tag: frontal_landmarks(v, fc, nrm, o, H, 600.0, f50, out, tag), o0, H0)
    o, H = mr.head_frame(L3)
    d_em = float(np.linalg.norm(L3[mr.EYE_L_IDX + mr.EYE_R_IDX].mean(0) - L3[mr.MOUTH_IDX].mean(0)))

    views = select_views(os.environ.get("RENDER_VIEWS"))
    from PIL import Image
    meta = []
    for kind, yaw, pitch, fe in views:
        f = mr.f_px(fe, SIZE)
        dist = f * d_em / TARGET_PX
        R, t = mr.camera_in_world(o, H, yaw, pitch, dist)
        img, depth, tri, vis = mr.render(v, fc, nrm, R, t, f, SIZE)
        name = view_name(kind, yaw, pitch, fe)
        Image.fromarray(img).save(os.path.join(vdir, name + ".png"))
        np.savez_compressed(os.path.join(vdir, name + ".npz"), R=R, t=t, f=f, size=SIZE,
                            depth=np.where(np.isfinite(depth), depth, 0).astype(np.float32),
                            tri=tri.astype(np.int32), visible=np.packbits(vis))
        meta.append({"name": name, "kind": kind, "yaw": yaw, "pitch": pitch, "f_equiv_mm": fe, "f_px": f,
                     "dist_mm": dist})
    # head-frame mesh and landmarks for the evaluation
    vh = (v - o) @ H.T
    np.savez_compressed(os.path.join(out, "mesh.npz"), v_world=v.astype(np.float32), faces=fc,
                        v_head=vh.astype(np.float32), o=o, H=H, L3_world=L3.astype(np.float32),
                        L3_head=((L3 - o) @ H.T).astype(np.float32))
    json.dump({"t1": os.path.basename(t1), "size": SIZE, "target_px": TARGET_PX, "eye_mouth_mm": d_em,
               "n_vertices": int(len(v)), "n_faces": int(len(fc)), "mesh_qc": mesh_qc, "frame_source": frame_source,
               "render_views": os.environ.get("RENDER_VIEWS") or "all", "views": meta},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    # QC sheet: the grid views present, one row per pitch
    grid = [m for m in meta if m["kind"] == "grid"]
    ys = sorted({m["yaw"] for m in grid})
    tile = {(m["yaw"], m["pitch"]): np.asarray(Image.open(os.path.join(vdir, m["name"] + ".png")).resize((128, 128)))
            for m in grid}
    blank = np.zeros((128, 128, 3), np.uint8)
    rows = [np.hstack([tile.get((y, p), blank) for y in ys]) for p in sorted({m["pitch"] for m in grid})]
    Image.fromarray(np.vstack(rows)).save(os.path.join(out, "qc_sheet.png"))
    print(json.dumps({"views": len(meta), "n_vertices": int(len(v)), "eye_mouth_mm": round(d_em, 1),
                      "markers_removed": len(mesh_qc.get("removed_markers", []))}))


if __name__ == "__main__":
    main()
