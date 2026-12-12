"""QC sheet for src/ageing_delta.py: signed change (mm) on the reference surface, one column per session.

Usage: python ageing_qc.py AGEING_DIR REF_MESH_DIR OUT_PNG [CLIM_MM=3]

When delta_<row>.npz holds both fields (two-body run), the sheet has two rows: top = skull only (cranium-aligned
rigid, `delta_cranium`), bottom = two-body (cranium + mandible, blended, `delta`); a row whose jaw registration
failed shows the skull-only map in both rows and says so. Older single-field files give one row.
Each panel draws the per-vertex delta exactly as stored: no smoothing and no spatial window of any shape. NaN (no
correspondence) is light grey. Titles carry row, age, scanner, status, scalp residual and jaw pose. Region medians
of both variants are written next to the PNG (<OUT>.json). Private QC only: never publish these panels.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ageing_delta import FRONT_Z_MM, region_masks, to_head  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src, ref_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    clim = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    h = to_head(ref["v_world"].astype(np.float64), ref["o"], ref["H"])
    regs = region_masks(h)
    summary = json.load(open(os.path.join(src, "ageing_delta.json")))
    recs = [r for r in summary if os.path.exists(os.path.join(src, f"delta_{r['row']}.npz"))]
    if not recs:
        sys.exit("no delta_<row>.npz files next to ageing_delta.json")
    data = {r["row"]: np.load(os.path.join(src, f"delta_{r['row']}.npz")) for r in recs}
    two = all("delta_cranium" in z.files for z in data.values())
    variants = [("skull only", "delta_cranium"), ("two-body", "delta")] if two else [("as stored", "delta")]
    front = h[:, 2] > FRONT_Z_MM
    order = np.argsort(h[front, 2])  # far vertices first, nearest drawn on top
    xs, ys = h[front, 0][order], h[front, 1][order]
    n, nv = len(recs), len(variants)
    fig, axes = plt.subplots(nv, n, figsize=(2.9 * n, 3.9 * nv + 0.7), squeeze=False)
    sc, table = None, []
    for c, r in enumerate(recs):
        j = r.get("jaw") or {}
        jtxt = (f"jaw {j['status']}\n{j['rot_deg']:.1f} deg, chin {j['chin_shift_mm']:.1f} mm" if "rot_deg" in j
                else (f"jaw {j['status']}" if j else ""))
        scalp = r.get("scalp_abs_median_mm") or {}
        sres = "/".join(f"{v:.2f}" for v in scalp.values()) if scalp else "n/a"
        row_tab = {"row": r["row"], "age": r.get("age"), "epoch": r.get("epoch"), "status": r["status"], "jaw": j}
        for k, (label, field) in enumerate(variants):
            ax = axes[k, c]
            d = data[r["row"]][field]
            row_tab[label] = {g: (round(float(np.nanmedian(d[m])), 2) if np.isfinite(d[m]).any() else None)
                              for g, m in regs.items()}
            dd = d[front][order]
            ok = np.isfinite(dd)
            ax.scatter(xs[~ok], ys[~ok], s=0.3, c="0.85", linewidths=0, rasterized=True)
            sc = ax.scatter(xs[ok], ys[ok], s=0.3, c=dd[ok], cmap="RdBu_r", vmin=-clim, vmax=clim, linewidths=0,
                            rasterized=True)
            if k == 0:
                when = f"age {r['age']:.1f}" if r.get("age") is not None else (r.get("epoch") or "")
                ax.set_title(f"{r['row']}  {when}\n{r['model']}  {r['status']}\nscalp |d| {sres} mm",
                             fontsize=7.5, color="crimson" if r["status"] != "ok" else "black")
            elif jtxt:
                ax.set_title(jtxt, fontsize=7.5, color="crimson" if j.get("status") != "ok" else "black")
            if c == 0:
                ax.text(-0.08, 0.5, label, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=9)
            ax.set_aspect("equal")
            ax.axis("off")
        table.append(row_tab)
    if sc is not None:
        fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.03, pad=0.02,
                     label=f"signed change vs reference row (mm, +outward), clipped at +-{clim:g}")
    fig.suptitle("Ageing delta QC: skull-only vs two-body (per-vertex, unsmoothed)" if two else
                 "Ageing delta QC (per-vertex, unsmoothed)", fontsize=10)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    json.dump(table, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    print(json.dumps({"png": os.path.basename(out), "sessions": n, "variants": [v[0] for v in variants],
                      "failed": [r["row"] for r in recs if r["status"] != "ok"],
                      "jaw_failed": [r["row"] for r in recs if (r.get("jaw") or {}).get("status") not in (None, "ok")]}))


if __name__ == "__main__":
    main()
