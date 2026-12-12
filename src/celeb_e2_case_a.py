"""E2 (amendment A1): the Case A participant's own photos (Case A) placed on the celebrity ladder, 3DDFA-V2, CPU.

Rebuilds V and the protocol template (shape zeroed, expression kept) from the 3DDFA parameters already saved by
the Case A run, so no image is read. Reports the to-template distance and the pair distance among her photos next
to the per-identity values of the celebrity arm. Aggregates only; her photos and meshes stay private.

Usage (system Python with torch + the 3DDFA_V2 checkout):
    python src/celeb_e2_case_a.py --p0 CASE_A_TDDFA_DIR CPU_DIR
Writes CPU_DIR/analysis/e2_case_a.json.
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_tddfa  # noqa: E402
from celeb_frames import mesh_residual  # noqa: E402

STEP = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("case_dir")
    ap.add_argument("cpu")
    a = ap.parse_args()
    _, tddfa = run_tddfa.load("mb1_120x120.yml")
    u = np.asarray(tddfa.bfm.u, np.float64).reshape(-1, 3)
    R = []
    for f in sorted(glob.glob(os.path.join(a.case_dir, "photo_*.npz"))):
        z = np.load(f)
        if str(z["status"]) != "ok":
            continue
        par = z["param"].astype(np.float32)
        pid0 = par.copy()
        pid0[12:52] = 0.0
        V, Vm = (tddfa.recon_vers([q], [z["roi_box"]], dense_flag=True)[0].T.astype(np.float64) for q in (par, pid0))
        if np.abs(V - z["V"]).max() > 1e-2:
            raise ValueError(f"{os.path.basename(f)}: rebuilt V differs from the stored V")
        R.append(mesh_residual(V, Vm, u / 1000.0)[::STEP])
    R = np.array(R)
    a_k = np.linalg.norm(R, axis=2).mean(1)
    b_k = [np.linalg.norm(R[i] - R[j], axis=1).mean() for i, j in itertools.combinations(range(len(R)), 2)]
    m = json.load(open(os.path.join(a.cpu, "analysis", "metrics.json")))["tddfa"]
    b_cel = np.array(m["per_identity"]["b"])
    res = {"method": "3DDFA-V2 mb1", "n_photos": int(len(R)),
           "kate_a_to_template_mm": {"median": round(float(np.median(a_k)), 3), "min": round(float(a_k.min()), 3),
                                     "max": round(float(a_k.max()), 3)},
           "kate_b_within_mm": {"mean": round(float(np.mean(b_k)), 3), "median": round(float(np.median(b_k)), 3)},
           "celebrity_b_within_mm_per_identity": {"min": round(float(b_cel.min()), 3),
                                                  "median": round(float(np.median(b_cel)), 3),
                                                  "max": round(float(b_cel.max()), 3)},
           "kate_b_rank_among_celebrities": f"{int((b_cel < np.mean(b_k)).sum()) + 1} of {len(b_cel) + 1}",
           "celebrity_ladder_median_mm": {k: v[0] for k, v in m["ladder_median"].items() if v}}
    json.dump(res, open(os.path.join(a.cpu, "analysis", "e2_case_a.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
