"""Case A report: avatar error on the Case A participant's real photos against her own MRI skin (level C), next to the same methods
on MRI renders (paper_analysis.json). Numbers only in the JSON; the figure shows no face.

Usage: python tools/case_a_report.py SCAN PAPER_ANALYSIS_JSON OUT_DIR
SCAN: kate_photos scan dir (evaluated with evaluate.py; views are photos, see src/photo_views.py).
Regions whose MRI skin is not usable in this scan are listed in EXCLUDED (2022 thick-slice T1 SE: the mouth and chin
surface is broken, visual check 2026-11-09); they are reported but not summarised.
Summary per method: median over photos of the median of the usable region medians (same summary computed for the
render benchmark from its per-region medians, so the two columns compare like with like).
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from paper_analysis import REGIONS, label  # noqa: E402

EXCLUDED = ["lips", "chin"]
USABLE = [g for g in REGIONS if g not in EXCLUDED]


def collect(scan):
    out = {}
    for f in sorted(glob.glob(os.path.join(scan, "eval*.json"))):
        for r in json.load(open(f)):
            if r.get("status") != "ok" or not r.get("photo"):
                continue
            for k, v in r.items():
                if not (k.endswith("_C") and isinstance(v, dict)):
                    continue
                reg = v.get("face", {}).get("regions_median_abs")
                if reg:
                    out.setdefault(k[:-2], {})[r["view"]] = {"regions": reg, "icp_scale": v["icp_scale"],
                                                             "scale_bounded": v["icp_scale_bounded"]}
    return out


def summary(per_view):
    rows = {}
    for m, views in per_view.items():
        reg = {g: [views[v]["regions"].get(g) for v in views] for g in REGIONS}
        reg_med = {g: (float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None)
                   for g, xs in reg.items()}
        per_photo = [float(np.median([views[v]["regions"][g] for g in USABLE if views[v]["regions"].get(g) is not None]))
                     for v in sorted(views)]
        rows[m] = {"n_photos": len(views), "regions_median_mm": reg_med,
                   "usable_face_mm": float(np.median(per_photo)), "per_photo_usable_face_mm": per_photo,
                   "range_mm": [min(per_photo), max(per_photo)],
                   "scale_bound_hit": int(sum(views[v]["scale_bounded"] for v in views))}
    return rows


def main():
    scan, pa, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    rows = summary(collect(scan))
    rel = json.load(open(pa))["avatar_vs_ageing"]
    for m, r in rows.items():
        if m in rel:
            r["renders_usable_face_mm"] = float(np.median([rel[m][g]["avatar_mm"] for g in USABLE]))
    res = {"excluded_regions": EXCLUDED, "usable_regions": USABLE, "methods": rows}
    json.dump(res, open(os.path.join(out, "case_a.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import paper_analysis as pa_mod
    pa_mod._style(plt)
    order = sorted(rows, key=lambda m: rows[m]["usable_face_mm"])
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(order) + 1.3), layout="constrained")
    for i, m in enumerate(order):
        kw = pa_mod._marker_kw(m) if pa_mod.base_method(m) in pa_mod.FAMILY else dict(marker="o", color="0.3")
        lo, hi = rows[m]["range_mm"]
        ax.plot([lo, hi], [i, i], color=kw["color"], lw=1.2, alpha=kw.get("alpha", 1))
        ax.plot([rows[m]["usable_face_mm"]], [i], ls="", **kw)
        if "renders_usable_face_mm" in rows[m]:
            ax.plot([rows[m]["renders_usable_face_mm"]], [i], ls="", marker="|", ms=11, mew=2, color=pa_mod.INK2)
    ax.set_yticks(range(len(order)), [f"{label(m)}  ({rows[m]['n_photos']} photos)" for m in order])
    ax.set_xlim(left=0)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(f"face error, median |d| (mm), {len(USABLE)} regions without {' and '.join(EXCLUDED)}; "
                  "bar = range over photos")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=pa_mod.INK2, label="the Case A participant's real photos vs her MRI"),
                       Line2D([], [], marker="|", ls="", ms=11, mew=2, color=pa_mod.INK2,
                              label="same method on MRI renders (7 scans)")], loc="lower right")
    ax.set_title("Case A   the Case A participant's real photos vs her own MRI skin (2022), best similarity fit")
    fig.savefig(os.path.join(out, "fig_case_a.png"), dpi=200)
    print(json.dumps({m: round(rows[m]["usable_face_mm"], 2) for m in order}))


if __name__ == "__main__":
    main()
