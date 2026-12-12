"""Amendment A2 summary: forehead signed-error profile per method over scans (level C, one view).

Reads the a2_dump.py samples (<scan>__<model>__<view>.npz), computes each scan's forehead band profile with
src/forehead_profile.profile (Gaussian window inside the forehead mask, sd = band width / sqrt(12)), then per model
and band the median over scans of the per-scan median signed and median absolute error, with a bootstrap 95% CI
over scans. Also the whole-forehead median per scan. Usage:
python a2_summary.py SAMPLES_DIR OUT_JSON [--edges 40 50 60 70 80] [--seed 20261114]
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ageing_delta import region_masks, to_head  # noqa: E402
from forehead_profile import profile  # noqa: E402

N_BOOT = 2000


def ci(values, rng):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None, [None, None], 0
    b = [np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)]
    return float(np.median(v)), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], len(v)


def summarize(samples_dir, edges, seed):
    files = sorted(glob.glob(os.path.join(samples_dir, "*__*__*.npz")))
    if not files:
        raise ValueError(f"no a2_dump samples in {samples_dir}")
    sigma = (edges[1] - edges[0]) / np.sqrt(12.0)
    per = {}
    for f in files:
        scan, model, _ = os.path.basename(f)[:-4].split("__")
        with np.load(f, allow_pickle=False) as z:
            bands = profile(z["sample_world"], z["signed_error"], z["o"], z["H"], edges_mm=edges, sigma_mm=sigma,
                            level="C")
            h = to_head(z["sample_world"], z["o"], z["H"])
            fh = region_masks(h)["forehead"]
            whole = (float(np.median(z["signed_error"][fh])), float(np.median(np.abs(z["signed_error"][fh])))) \
                if fh.any() else (None, None)
        per.setdefault(model, {})[scan] = {"bands": bands, "forehead_signed": whole[0], "forehead_abs": whole[1],
                                           "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()}
    rng = np.random.default_rng(seed)
    out = {}
    for model in sorted(per):
        scans = per[model]
        row = {"n_scans": len(scans), "bands": []}
        for i in range(len(edges) - 1):
            s = ci([d["bands"][i]["median_signed_mm"] for d in scans.values()], rng)
            a = ci([d["bands"][i]["median_abs_mm"] for d in scans.values()], rng)
            row["bands"].append({"low_mm": edges[i], "high_mm": edges[i + 1], "n_scans": s[2],
                                 "median_signed_mm": s[0], "signed_ci95": s[1],
                                 "median_abs_mm": a[0], "abs_ci95": a[1]})
        s = ci([d["forehead_signed"] for d in scans.values()], rng)
        a = ci([d["forehead_abs"] for d in scans.values()], rng)
        row["forehead"] = {"median_signed_mm": s[0], "signed_ci95": s[1], "median_abs_mm": a[0], "abs_ci95": a[1]}
        row["per_scan"] = scans
        out[model] = row
    return {"schema": "a2-forehead-summary-v1", "edges_mm": edges, "sigma_mm": sigma, "seed": seed,
            "n_files": len(files), "models": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples_dir")
    ap.add_argument("out_json")
    ap.add_argument("--edges", type=float, nargs="+", default=[40, 50, 60, 70, 80])
    ap.add_argument("--seed", type=int, default=20261114)
    a = ap.parse_args()
    res = summarize(a.samples_dir, a.edges, a.seed)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    for m, r in res["models"].items():
        fh = r["forehead"]
        print(f"{m:22s} n={r['n_scans']:2d} forehead signed {fh['median_signed_mm']:+.2f} abs {fh['median_abs_mm']:.2f} | "
              + " ".join(f"{b['low_mm']:.0f}-{b['high_mm']:.0f}:{b['median_signed_mm']:+.1f}" for b in r["bands"]
                         if b["median_signed_mm"] is not None))


if __name__ == "__main__":
    main()
