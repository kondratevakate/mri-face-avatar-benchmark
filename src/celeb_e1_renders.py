"""E1 (amendment A1): do the FLAME-based methods carry the person on the untextured MRI renders?

Same identity residual as on the photographs (V aligned to its own V_mean over the FLAME face mask, carried into
the FLAME mean frame, mm; eyeballs are not in the mask), computed on the stored MRI-arm outputs:
- grid: 7 acquisitions x 50 views. Persons: SIMON, MyConnectome (4 sessions of one person), IXI 102, MIDA model.
  Pose-matched views (|yaw| <= 15, |pitch| <= 15, plus the frontal focal-length sweep without its 50 mm
  duplicate) correspond to the pose range of the photo arm; all views are the secondary set.
- ixi47: 47 people, frontal view: distances between different people.

Reported per method: distance to the template (a), view-to-view distance within an acquisition, distance between
sessions of one person, distance between people, and rank-1 identification of the person from one view
(leave-one-view-out nearest neighbour over 4 persons, one MyConnectome session, so persons are balanced).
The matching photo-arm numbers are printed next to them.

Usage (system Python): python src/celeb_e1_renders.py --p0 E1_DIR PHOTO_ANALYSIS_DIR
Writes E1_DIR/e1_metrics.json (aggregates only).
"""
import argparse
import glob
import itertools
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flame_assets  # noqa: E402
from celeb_frames import mesh_residual  # noqa: E402

METHODS = ("deca", "mica", "smirk", "gagavatar")
PERSON = {"simon_s099": "simon", "mida_v1": "mida", "ixi_102": "ixi102", "myc_ses-003": "myc", "myc_ses-006": "myc",
          "myc_ses-008": "myc", "myc_ses-010": "myc"}
BALANCED = ("simon_s099", "mida_v1", "ixi_102", "myc_ses-003")


def residual(f, F):
    z = np.load(f)
    if str(z["status"]) != "ok" or "V_mean" not in z.files:  # early runs were stored without the template
        return None
    return mesh_residual(z["V"], z["V_mean"], F["v"], F["face"]).astype(np.float32)


def view_pose(name):
    m = re.match(r"(grid|dolly)_y([+-]\d+)_p([+-]\d+)_f(\d+)", name)
    return m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))


def pd(a, b):
    return float(np.linalg.norm(a - b, axis=1).mean())


def med(x):
    return round(float(np.median(x)), 3) if len(x) else None


def grid_stats(R, views, scans, matched_only):
    keep = []
    for k, (v, s) in enumerate(zip(views, scans)):
        kind, y, p, f = view_pose(v)
        if matched_only and (abs(y) > 15 or abs(p) > 15 or (kind == "dolly" and f == 50)):
            continue
        if not matched_only and kind == "dolly" and f == 50:
            continue
        keep.append(k)
    keep = np.array(keep)
    R, scans = R[keep], np.array(scans)[keep]
    pers = np.array([PERSON[s] for s in scans])
    n = len(R)
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = np.linalg.norm(R - R[i], axis=2).mean(1)
    iu = np.triu_indices(n, 1)
    same_scan = (scans[:, None] == scans[None, :])[iu]
    same_pers = (pers[:, None] == pers[None, :])[iu]
    d = D[iu]
    bal = np.isin(scans, BALANCED)
    Db = np.where(np.eye(bal.sum(), dtype=bool), np.inf, D[np.ix_(bal, bal)])
    hit = pers[bal][Db.argmin(1)] == pers[bal]
    chance = float(np.mean([(np.sum(pers[bal] == p) - 1) / (bal.sum() - 1) for p in pers[bal]]))
    return {"n_views": int(n), "views_per_acquisition": int(n // len(set(scans))),
            "a_to_template_mm": med(np.linalg.norm(R, axis=2).mean(1)),
            "within_acquisition_view_to_view_mm": med(d[same_scan]),
            "same_person_other_session_mm": med(d[same_pers & ~same_scan]),
            "between_people_mm": med(d[~same_pers]),
            "ratio_between_people_over_within_acquisition": round(float(np.median(d[~same_pers])
                                                                        / np.median(d[same_scan])), 2),
            "rank1_person_balanced": round(float(hit.mean()), 3), "rank1_chance": round(chance, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("e1")
    ap.add_argument("photo_analysis")
    a = ap.parse_args()
    F = flame_assets.load()
    res = {"note": "identity residual on untextured MRI renders, same definition as on photographs; mm"}
    for m in METHODS:
        R, views, scans, failed = [], [], [], 0
        for scan in sorted(PERSON):
            # grid-vmean holds the reruns that store V and V_mean from one run; use it whole where it exists
            sub = "grid-vmean" if os.path.isdir(os.path.join(a.e1, "grid-vmean", scan, f"pred_{m}")) else "grid"
            for f in sorted(glob.glob(os.path.join(a.e1, sub, scan, f"pred_{m}", "*.npz"))):
                r = residual(f, F)
                if r is None:
                    failed += 1
                    continue
                R.append(r), views.append(os.path.splitext(os.path.basename(f))[0]), scans.append(scan)
        out = {"grid_views_failed_or_without_template": failed}
        if len(R) >= 7 * 30:  # methods without a face at steep views still cover the pose-matched views
            R = np.array(R)
            out["grid_pose_matched"] = grid_stats(R, views, scans, True)
            out["grid_all_views"] = grid_stats(R, views, scans, False)
        X = [residual(f, F) for f in sorted(glob.glob(os.path.join(a.e1, "ixi47", "*", f"pred_{m}", "*.npz")))]
        n_fail = sum(x is None for x in X)
        X = np.array([x for x in X if x is not None])
        if len(X) > 2:
            out["ixi47_frontal"] = {"n_people": int(len(X)), "failed": n_fail,
                                    "a_to_template_mm": med(np.linalg.norm(X, axis=2).mean(1)),
                                    "between_people_mm": med([pd(X[i], X[j]) for i, j in
                                                              itertools.combinations(range(len(X)), 2)])}
        pf = os.path.join(a.photo_analysis, f"metrics_{m}.json")
        if os.path.exists(pf):
            p = json.load(open(pf))
            lad = p["ladder_median"]
            out["photos_for_comparison"] = {"a_to_template_mm": p["a_to_template"][0],
                                            "same_photo_perturbed_mm": lad["L0_perturbed"][0],
                                            "same_person_le1y_mm": lad["L1_same_le1y"][0],
                                            "strangers_mm": lad["L4_strangers"][0],
                                            "rank1": p["test1"]["rank1"][0], "rank1_chance": p["test1"]["rank1_chance"]}
        res[m] = out
    json.dump(res, open(os.path.join(a.e1, "e1_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
