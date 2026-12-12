"""Design checks on saved evaluation files (no method is rerun, no mesh is read).

Reads every eval*.json under an evaluation root (one folder per scan, as written by evaluate.py) and reports, for
one view (default: the frontal view of the protocol) and for both placements,
  - B: true camera, only a shift along the viewing axis fitted (the output keeps the size and pose it implies),
  - C: best-fit alignment (trimmed similarity ICP),
the median over scans of the face-masked median |d|, the coverage, and the paired difference method minus its own
default face, each with a 95 % interval from a bootstrap over scans; and the scale the similarity fit applied.

Usage: python design_checks.py EVAL_ROOT OUT_JSON [VIEW]
The view is an explicit argument with one documented default; nothing else is configurable.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from paper_analysis import CONTROL, N_BOOT  # noqa: E402

FRONTAL = "grid_y+000_p+00_f050"
SEED = 20261116


def load_view(eval_root, view):
    """{(scan, model, level): face metrics of that view}; level C also carries icp_scale."""
    out = {}
    for f in sorted(glob.glob(os.path.join(eval_root, "*", "eval*.json"))):
        scan = os.path.basename(os.path.dirname(f))
        for r in json.load(open(f)):
            if r.get("status") != "ok" or r.get("view") != view:
                continue
            for k, v in r.items():
                if not (isinstance(v, dict) and k[-2:] in ("_B", "_C") and "face" in v):
                    continue
                if "median_abs" not in v["face"]:  # too few predicted points in the face mask: not scored
                    continue
                model = k[:-2] + ("_mb05" if os.path.basename(f) == "eval_mb05.json" else "")
                row = {"median_abs": v["face"]["median_abs"], "coverage": v["face"]["completeness_frac_within"]}
                if k.endswith("_C"):
                    row["icp_scale"] = v["icp_scale"]
                out[(scan, model, k[-1])] = row
    return out


def boot_median(v, rng):
    v = np.asarray(v, float)
    b = [np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)]
    return {"n_scans": int(len(v)), "median": float(np.median(v)),
            "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}


def summarize(ev, rng):
    models = sorted({m for _, m, _ in ev})
    res = {"methods": {}, "vs_default_face": {}}
    for m in models:
        res["methods"][m] = {}
        for lv in "BC":
            rows = [r for (s, mm, ll), r in sorted(ev.items()) if mm == m and ll == lv]
            if not rows:
                continue
            e = boot_median([r["median_abs"] for r in rows], rng)
            e["coverage"] = float(np.median([r["coverage"] for r in rows]))
            if lv == "C":
                sc = np.array([r["icp_scale"] for r in rows])
                e["icp_scale"] = {"median": float(np.median(sc)), "q10": float(np.quantile(sc, 0.1)),
                                  "q90": float(np.quantile(sc, 0.9))}
            res["methods"][m][lv] = e
    for m, c in CONTROL.items():
        for lv in "BC":
            d = [ev[(s, m, lv)]["median_abs"] - ev[(s, c, lv)]["median_abs"]
                 for (s, mm, ll) in sorted(ev) if mm == m and ll == lv and (s, c, lv) in ev]
            if d:
                res["vs_default_face"].setdefault(m, {"control": c})[lv] = boot_median(d, rng)
    return res


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    root, out = sys.argv[1], sys.argv[2]
    view = sys.argv[3] if len(sys.argv) == 4 else FRONTAL
    ev = load_view(root, view)
    if not ev:
        sys.exit(f"no ok rows for view {view} under {root}")
    res = {"eval_root": os.path.basename(os.path.normpath(root)), "view": view, "n_boot": N_BOOT, "seed": SEED,
           "levels": {"B": "true camera, depth shift only", "C": "best-fit alignment (trimmed similarity ICP)"},
           **summarize(ev, np.random.default_rng(SEED))}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(f"{len(res['methods'])} models, view {view} -> {out}")


if __name__ == "__main__":
    main()
