"""QC sheet of signed-distance maps written by repeat_agreement_pairs.py (one sheet per person, all pairs, evenly listed).

Usage: python pob_map_qc.py MAP_DIR OUT_PNG [CLIM_MM]
Front view (x = left-right, z = up) of scan-A face vertices coloured by signed distance to the motion-corrected scan B
(diverging, +-CLIM_MM, default 1.5). Grey = missing (|d| > 15 mm or no match); black = vertices of dropped regions.
Region outlines are not drawn. The sheet shows geometry of a person: it stays in the private data folder, never in git.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    map_dir, out_png = sys.argv[1:3]
    clim = float(sys.argv[3]) if len(sys.argv) == 4 else 1.5
    files = sorted(glob.glob(os.path.join(map_dir, "*_map.npz")))
    if not files:
        sys.exit(f"no maps in {map_dir}")
    n = len(files)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.8 * rows), squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.75")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, f in zip(axes.ravel(), files):
        m = np.load(f)
        xyz, d, dropped = m["xyz"], m["d"], m["dropped"]
        order = np.argsort(xyz[:, 1])  # far to near, so the nearest surface is drawn last
        sc = ax.scatter(xyz[order, 0], xyz[order, 2], c=np.ma.masked_invalid(d[order]), s=1.2, cmap=cmap,
                        vmin=-clim, vmax=clim, linewidths=0)
        if dropped.any():
            ax.scatter(xyz[dropped, 0], xyz[dropped, 2], s=1.2, c="k", linewidths=0)
        ad = np.abs(d[np.isfinite(d) & ~dropped])
        ax.set_title(f"{os.path.basename(f)[:-8]}\nmed|d|={np.median(ad):.2f} mm, missing={np.isnan(d[~dropped]).mean():.1%}",
                     fontsize=7)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.colorbar(sc, ax=axes, shrink=0.5, label="signed distance (mm)")
    fig.savefig(out_png, dpi=110)
    print(f"{n} maps -> {out_png}")


if __name__ == "__main__":
    main()
