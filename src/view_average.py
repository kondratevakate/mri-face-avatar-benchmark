"""Does averaging one method's reconstructions over several views help? (the PI's extra (b), 2026-11-08.)

Usage: python view_average.py VARIANT SCAN_DIR [SCAN_DIR ...]     VARIANT as in evaluate.py (raw, ext:<method>)
Each view's prediction is placed exactly as level C of evaluate.py (true camera, depth offset, bounded similarity
ICP to the MRI). Views of one method share the vertex order (fixed topology), so the placed clouds can be averaged
vertex by vertex. The average is scored with the same face mask and metrics. This is an oracle-placement upper bound
of multi-view averaging: the placement itself uses the MRI. Methods whose output size differs between views are
reported as not averageable. Writes SCAN_DIR/view_average_<variant>.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402

SETS = {  # name -> view names (grid at 50 mm); one-view rows give the single-view baseline on the same scan
    "1_frontal": ["grid_y+000_p+00_f050"],
    "3_yaw": ["grid_y-030_p+00_f050", "grid_y+000_p+00_f050", "grid_y+030_p+00_f050"],
    "9_yaw_pitch": [f"grid_y{y:+04d}_p{p:+03d}_f050" for p in (-15, 0, 15) for y in (-30, 0, 30)],
}


def placed(scan, pdir, key, name, tgt, o):
    pred = np.load(os.path.join(scan, pdir, name + ".npz"))
    if str(pred["status"]) != "ok":
        return None
    cam = np.load(os.path.join(scan, "views", name + ".npz"))
    R, t, f, size = cam["R"], cam["t"], float(cam["f"]), int(cam["size"])
    P0 = ev.lift_known_camera(pred[key].astype(np.float64), R, t, f, size, o)
    PB, _ = ev.fit_depth_offset(P0, R[2], tgt)
    PC, _, _ = ev.similarity_icp(PB, tgt)
    vis = np.unpackbits(cam["visible"])[: len(tgt.v)].astype(bool)
    return PC, vis


def run(scan, variant):
    pdir, models = ev.resolve_variant(variant)
    model, key = models[0]
    mesh = np.load(os.path.join(scan, "mesh.npz"))
    tgt = ev.Target(mesh["v_world"].astype(np.float64), mesh["faces"])
    face, regs = ev.face_mask(tgt.v, mesh["o"], mesh["H"])
    cache, out = {}, {"scan": os.path.basename(scan), "model": model, "sets": {}}
    for sname, names in SETS.items():
        clouds = []
        for n in names:
            if n not in cache:
                p = os.path.join(scan, pdir, n + ".npz")
                cache[n] = placed(scan, pdir, key, n, tgt, mesh["o"]) if os.path.exists(p) else None
            if cache[n] is not None:
                clouds.append(cache[n])
        if len(clouds) < len(names):
            out["sets"][sname] = {"status": f"only {len(clouds)}/{len(names)} views ok"}
            continue
        if len({c[0].shape for c in clouds}) != 1:
            out["sets"][sname] = {"status": "not averageable (vertex count differs between views)"}
            continue
        P = np.mean([c[0] for c in clouds], axis=0)
        seen = np.any([c[1] for c in clouds], axis=0)
        d, j = tgt.signed(P)
        single = [float(np.median(np.abs(tgt.signed(c[0])[0][face[tgt.signed(c[0])[1]]]))) for c in clouds]
        out["sets"][sname] = {"status": "ok", "n_views": len(clouds),
                              "single_view_median_abs": single,
                              "average": ev.face_metrics(d, j, P, seen, face, regs, tgt.v)}
    json.dump(out, open(os.path.join(scan, f"view_average_{variant.replace(':', '-')}.json"), "w"), indent=1)
    return out


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    for scan in sys.argv[2:]:
        o = run(scan, sys.argv[1])
        print(json.dumps({"scan": o["scan"], "model": o["model"],
                          **{k: (round(v["average"]["median_abs"], 3) if v["status"] == "ok" else v["status"])
                             for k, v in o["sets"].items()}}), flush=True)


if __name__ == "__main__":
    main()
