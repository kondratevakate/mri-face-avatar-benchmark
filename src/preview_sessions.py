"""Private contact sheet of candidate scans: frontal and three-quarter renders of the outer head surface in the
scanner frame (no landmarks), for a visual pick of the evaluation target.

Usage (registration-env): python preview_sessions.py MANIFEST_CSV OUT_PNG ROW [ROW ...]   (ROW = 1-based manifest row)
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mrirender as mr  # noqa: E402

SIZE = 320


def views(t1):
    v, f = mr.head_mesh(t1, "t1_v1")  # SIMON T1 sessions only
    n = mr.vertex_normals(v, f)
    front = v[v[:, 1] > v[:, 1].max() - 40]
    o = np.array([front[:, 0].mean(), v[:, 1].max() - 70, front[:, 2].mean() - 20])
    H = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    f_px = mr.f_px(50, SIZE)
    out = []
    for yaw in (0, 45):
        R, t = mr.camera_in_world(o, H, yaw, 0, 420.0)
        out.append(mr.render(v, f, n, R, t, f_px, SIZE)[0])
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
    pick = [int(x) for x in sys.argv[3:]]
    fig, ax = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 5.4))
    ax = np.atleast_2d(ax).reshape(2, len(pick))
    for j, k in enumerate(pick):
        r = rows[k - 1]
        a, b = views(r["t1_path"])
        ax[0, j].imshow(a)
        ax[1, j].imshow(b)
        ax[0, j].set_title(f"row {k}, age {float(r['age']):.1f}\n{r['json_field_strength']} T {r['manufacturer']}",
                           fontsize=8)
        for i in (0, 1):
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=100)


if __name__ == "__main__":
    main()
