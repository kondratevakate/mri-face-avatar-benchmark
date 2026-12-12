"""Same-session repeat agreement with two registrations: the whole-head trimmed ICP of repeat_agreement_pairs and an ICP
fitted on the upper head only (forehead and vault, head-frame height > UPPER_MM), applied to the whole of scan B.
Answers whether a pair's rigid-region disagreement comes from a failed whole-head registration.

Usage: python repeat_icp_upper.py REF_MESH_DIR PAIRS_CSV OUT_JSON   (PAIRS_CSV as for repeat_agreement_pairs.py)
Writes partial results after every pair and prints progress with ETA. Aggregates only, no geometry.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pob_drift import angle_deg, load_scan, measure, rigid_from  # noqa: E402
from repeat_agreement_pairs import rigid_icp  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    ref_dir, pairs_csv, out_json = sys.argv[1:4]
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    ref_v = ref["v_world"].astype(np.float64)
    ref_tree = cKDTree(ref_v)
    with open(pairs_csv, newline="") as fh:
        pairs = list(csv.DictReader(fh))
    rows, start = [], time.time()
    for k, p in enumerate(pairs):
        rec = {"label": p["label"]}
        try:
            drop = tuple((p.get("drop_regions") or "").split())
            a = load_scan(p["t1_a"], ref_v, ref_tree, ref)
            b = load_scan(p["t1_b"], ref_v, ref_tree, ref)
            whole = rigid_icp(b["v"], a["tree"], a["v"])
            sub = b["v"][b["upper"]]
            fitted = rigid_icp(sub, cKDTree(a["v"][a["upper"]]), a["v"][a["upper"]])
            R_u, t_u = rigid_from(sub, fitted)
            R_w, _ = rigid_from(b["v"], whole)
            rec.update(whole=measure(a, whole, drop), upper=measure(a, b["v"] @ R_u.T + t_u, drop),
                       rotation_between_icps_deg=round(angle_deg(R_w @ R_u.T), 3))
        except Exception as e:  # recorded, never silently skipped
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
        with open(out_json, "w") as fh:
            json.dump(rows, fh, indent=1)
        el = time.time() - start
        print(f"pair {k + 1}/{len(pairs)} {p['label']} ETA {el / (k + 1) * (len(pairs) - k - 1) / 60:.0f} min "
              f"{json.dumps({x: rec.get(x) for x in ('whole', 'upper', 'error')})}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
