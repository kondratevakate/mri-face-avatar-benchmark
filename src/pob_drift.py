"""All same-session scan pairs of one Phantom of Bern person: is a one-sided surface shift a drift in time, an
atypical reference scan, a registration artifact or a contrast effect?

Usage: python pob_drift.py REF_MESH_DIR PAIRS_CSV OUT_JSON [MAX_SCANS]
PAIRS_CSV is the reference-based list used by repeat_agreement_pairs.py; the scan set is its t1_a plus all t1_b,
ordered by BIDS AcquisitionTime. Every pair (earlier = A, later = B) is measured twice: with the whole-head trimmed ICP
of repeat_agreement_pairs, and with an ICP fitted on the upper head only (head-frame height > UPPER_MM: forehead and
vault, no face below the eyes) whose rigid transform is then applied to the whole of scan B.
Signed distance is on scan-A vertices along scan-A normals (positive = scan B lies outward).
A per-scan offset model d(A,B) = L_B - L_A is fitted per region by least squares (first scan = 0); a good fit with L
rising in time means drift, L flat except the first scan means an atypical first scan.
Prints progress with ETA. Output holds aggregates only (no geometry).
"""
import csv
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mrirender as mr  # noqa: E402
from ageing_delta import region_masks  # noqa: E402
from repeat_agreement_pairs import (MAX_ABS_MM, MESH_CONFIG, MOBILE, REF_FIT_MAX_MM, RIGID,  # noqa: E402
                                    rigid_icp)

UPPER_MM = 40.0
REPORT = ("forehead", "temples", "periorbital", "cheeks", "lips", "chin")


def rigid_from(P, Q):
    """Rotation R and translation t with Q = P R^T + t (exact for point sets related by a rigid motion)."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, mq - mp @ R.T


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def fit_offsets(pairs, values, n):
    """Least squares L (L[0] = 0) for values[k] = L[j] - L[i] with pairs[k] = (i, j); returns L and the residual RMS."""
    X = np.zeros((len(pairs), n))
    for k, (i, j) in enumerate(pairs):
        X[k, i], X[k, j] = -1.0, 1.0
    y = np.asarray(values, float)
    sol = np.linalg.lstsq(X[:, 1:], y, rcond=None)[0]
    L = np.concatenate([[0.0], sol])
    return L, float(np.sqrt(np.mean((X @ L - y) ** 2)))


def load_scan(path, ref_v, ref_tree, ref):
    v, f = mr.head_mesh(path, MESH_CONFIG)
    v_ref = rigid_icp(v - v.mean(0) + ref_v.mean(0), ref_tree, ref_v)
    fit = float(np.median(ref_tree.query(v_ref, workers=-1)[0]))
    if fit > REF_FIT_MAX_MM:
        raise RuntimeError(f"reference fit {fit:.1f} mm for {os.path.basename(path)}")
    h = (v_ref - ref["o"]) @ ref["H"].T
    return {"v": v, "n": mr.vertex_normals(v, f), "tree": cKDTree(v), "regs": region_masks(h), "upper": h[:, 1] > UPPER_MM}


def measure(a, b_moved, drop):
    _, j = cKDTree(b_moved).query(a["v"], workers=-1)
    d = np.einsum("ij,ij->i", a["n"], b_moved[j] - a["v"])
    d[np.abs(d) > MAX_ABS_MM] = np.nan
    keep = {k: m for k, m in a["regs"].items() if k not in drop}
    out = {"signed": {k: round(float(np.nanmedian(d[keep[k]])), 3) for k in REPORT if k in keep}}
    for name, group in (("rigid", RIGID), ("mobile", MOBILE)):
        mask = np.any([keep[k] for k in group if k in keep], 0)
        out[name] = round(float(np.nanmedian(np.abs(d[mask]))), 3)
    return out


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    ref_dir, pairs_csv, out_json = sys.argv[1:4]
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    ref_v = ref["v_world"].astype(np.float64)
    ref_tree = cKDTree(ref_v)
    with open(pairs_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    drop = tuple((rows[0].get("drop_regions") or "").split())
    scans = []
    for path in sorted({r["t1_a"] for r in rows} | {r["t1_b"] for r in rows}):
        with open(path.replace(".nii.gz", ".json")) as fh:
            t = json.load(fh)["AcquisitionTime"]
        h, m, s = t.split(":")
        name = os.path.basename(path).split("acq-")[1].split("_T1w")[0]
        scans.append((int(h) * 60 + int(m) + float(s) / 60, name, path))
    scans.sort()
    if len(sys.argv) == 5:
        scans = scans[:int(sys.argv[4])]
    n = len(scans)
    t0 = scans[0][0]
    start = time.time()
    data = []
    for k, (_, name, path) in enumerate(scans):
        data.append(load_scan(path, ref_v, ref_tree, ref))
        print(f"mesh {k + 1}/{n} {name} {time.time() - start:.0f} s", flush=True)
    pairs = list(itertools.combinations(range(n), 2))
    results = []
    start = time.time()
    for k, (i, j) in enumerate(pairs):
        a, b = data[i], data[j]
        whole = rigid_icp(b["v"], a["tree"], a["v"])
        sub = b["v"][b["upper"]]
        fitted = rigid_icp(sub, cKDTree(a["v"][a["upper"]]), a["v"][a["upper"]])
        R_u, t_u = rigid_from(sub, fitted)
        upper = b["v"] @ R_u.T + t_u
        R_w, _ = rigid_from(b["v"], whole)
        results.append({"i": i, "j": j, "a": scans[i][1], "b": scans[j][1],
                        "gap_min": round(scans[j][0] - scans[i][0], 1),
                        "whole": measure(a, whole, drop), "upper": measure(a, upper, drop),
                        "rotation_between_icps_deg": round(angle_deg(R_w @ R_u.T), 3)})
        done = time.time() - start
        print(f"pair {k + 1}/{len(pairs)} ETA {done / (k + 1) * (len(pairs) - k - 1) / 60:.0f} min", flush=True)
        with open(out_json, "w") as fh:  # partial results survive an interruption
            json.dump({"scans": [{"name": s[1], "minutes_after_first": round(s[0] - t0, 1)} for s in scans],
                       "dropped_regions": list(drop), "pairs": results, "complete": False}, fh, indent=1)
    offsets = {}
    for variant in ("whole", "upper"):
        offsets[variant] = {}
        for region in REPORT:
            vals = [r[variant]["signed"].get(region) for r in results]
            if any(v is None for v in vals):
                continue
            L, rms = fit_offsets(pairs, vals, n)
            offsets[variant][region] = {"L_mm": [round(float(x), 2) for x in L], "residual_rms_mm": round(rms, 3),
                                        "raw_rms_mm": round(float(np.sqrt(np.mean(np.square(vals)))), 3)}
    with open(out_json) as fh:
        out = json.load(fh)
    out.update(offsets=offsets, complete=True)
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
