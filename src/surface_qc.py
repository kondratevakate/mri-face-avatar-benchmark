"""QC sheet for surface-agreement maps (test-retest and cross-contrast): frontal view, signed distance per point.

Usage: python surface_qc.py OUT_PNG CLIM_MM NPZ[@PREFIX] [NPZ[@PREFIX] ...]
Each NPZ holds <PREFIX>xyz (n x 3, RAS mm, face points) and <PREFIX>d (n, signed mm, NaN = no counterpart);
t1_repeat_agreement maps use no prefix, IXI maps use e.g. "T1_vs_T2_rigid_". Points are drawn as stored: no
smoothing, no spatial window of any shape; NaN is light grey. Panel title: file stem, prefix, median |d|, and the
missing fraction. Private QC only: the panels show MRI-derived faces.
"""
import json
import os
import sys

import numpy as np


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out, clim, specs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    if not specs:
        sys.exit(__doc__)
    n = len(specs)
    cols = min(n, 6)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 3.6 * rows + 0.6), squeeze=False)
    sc, summary = None, []
    for ax, spec in zip(axes.flat, specs):
        path, _, prefix = spec.partition("@")  # "@", not ":" (Windows drive letters)
        z = np.load(path)
        xyz, d = z[prefix + "xyz"].astype(np.float64), z[prefix + "d"].astype(np.float64)
        o = np.argsort(xyz[:, 1])  # posterior first, the face (RAS +y) drawn on top
        x, y, dd = xyz[o, 0], xyz[o, 2], d[o]
        ok = np.isfinite(dd)
        ax.scatter(-x[~ok], y[~ok], s=0.3, c="0.85", linewidths=0, rasterized=True)  # -x: subject's right on the left
        sc = ax.scatter(-x[ok], y[ok], s=0.3, c=dd[ok], cmap="RdBu_r", vmin=-clim, vmax=clim, linewidths=0,
                        rasterized=True)
        med = float(np.median(np.abs(dd[ok]))) if ok.any() else float("nan")
        miss = float(1 - ok.mean())
        stem = os.path.basename(path).replace(".npz", "")
        ax.set_title(f"{stem}\n{prefix.rstrip('_') or 'map'}\nmedian |d| {med:.2f} mm, missing {miss:.0%}", fontsize=7)
        ax.set_aspect("equal")
        ax.axis("off")
        summary.append({"map": stem, "pair": prefix.rstrip("_"), "median_abs_mm": round(med, 3), "missing": round(miss, 3)})
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if sc is not None:
        fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02,
                     label=f"signed distance (mm, +outward), clipped at +-{clim:g}")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
