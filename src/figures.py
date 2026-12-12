"""Aggregate figures and table over scans. Maps are drawn on the BFM mean template (no subject geometry), so the
figures carry no face of any participant. Usage: python figures.py OUT_DIR SCAN_DIR [SCAN_DIR ...]
Writes OUT_DIR/error_maps_yaw.png, yaw_curves.png, dolly_zoom.png, summary.json.
"""
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

YAW_ROWS = [-60, -30, 0, 30, 60]
COLS = [("tddfa_B", "3DDFA, known camera (B)"), ("tddfa_C", "3DDFA, oracle similarity (C)"),
        ("meanface_C", "Mean face, oracle (C)")]


def load(scans):
    rows, maps = [], {}
    for s in scans:
        for r in json.load(open(os.path.join(s, "eval.json"))):
            rows.append({**r, "scan": os.path.basename(s)})
        z = np.load(os.path.join(s, "eval_maps.npz"))
        for k in z.files:
            maps.setdefault(k.split("__")[0], {}).setdefault(k.split("__")[1], []).append(z[k].astype(np.float32))
    return rows, maps


def stack(maps, key, names):
    arr = [np.stack(maps[key][n]) for n in names if n in maps.get(key, {})]
    return np.concatenate(arr) if arr else None


def main():
    out, scans = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    rows, maps = load(scans)
    bfm = np.load(os.path.join(scans[0], "tddfa", "bfm.npz"))
    u = bfm["u"]
    ok = [r for r in rows if r["status"] == "ok"]

    # 1. per-vertex signed error maps by yaw (pitch 0, 50 mm), median over scans; yaws with no detection dropped
    yaw_rows = [y for y in YAW_ROWS if any(r["kind"] == "grid" and r["yaw"] == y and r["pitch"] == 0 for r in ok)]
    summary_missing = [y for y in YAW_ROWS if y not in yaw_rows]
    fig, axes = plt.subplots(len(yaw_rows), len(COLS), figsize=(3.2 * len(COLS), 3.0 * len(yaw_rows)), squeeze=False)
    for i, yaw in enumerate(yaw_rows):
        names = sorted({r["view"] for r in ok if r["kind"] == "grid" and r["yaw"] == yaw and r["pitch"] == 0})
        for j, (key, title) in enumerate(COLS):
            ax = axes[i, j]
            A = stack(maps, key, names)
            if A is None:
                ax.axis("off")
                continue
            m = np.median(A, 0)
            sc = ax.scatter(u[:, 0], u[:, 1], c=m, s=0.4, cmap="RdBu_r", vmin=-6, vmax=6, rasterized=True)
            ax.set_aspect("equal")
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.text(-0.05, 0.5, f"yaw {yaw:+d}°", transform=ax.transAxes, rotation=90, va="center", ha="right")
    fig.colorbar(sc, ax=axes, shrink=0.4, label="signed distance to MRI skin, mm (+ outside)")
    if summary_missing:
        fig.suptitle("no face detected at yaw " + ", ".join(f"{y:+d}" for y in summary_missing), fontsize=9)
    fig.savefig(os.path.join(out, "error_maps_yaw.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. error vs yaw, seen vs hallucinated
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    summary = {"n_scans": len(scans), "views_ok": len(ok), "views": len(rows), "by_yaw": {}, "dolly": {}}
    for ax, lev in zip(axes, ("B", "C")):
        for model, ls in (("tddfa", "-"), ("meanface", "--")):
            for part, col in (("seen", "C0"), ("unseen", "C3")):
                ys = []
                for yaw in sorted({r["yaw"] for r in ok if r["kind"] == "grid"}):
                    v = [r[f"{model}_{lev}"][f"median_abs_{part}"] for r in ok
                         if r["kind"] == "grid" and r["yaw"] == yaw and r["pitch"] == 0]
                    v = [x for x in v if x is not None]
                    ys.append((yaw, np.median(v) if v else np.nan))
                    summary["by_yaw"].setdefault(f"{model}_{lev}_{part}", {})[yaw] = ys[-1][1]
                ax.plot(*zip(*ys), ls=ls, color=col, marker="o", ms=3, label=f"{model} {part}")
        ax.set_title(f"level {lev}")
        ax.set_xlabel("camera yaw, deg")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median |distance|, mm")
    axes[1].legend(fontsize=7)
    fig.savefig(os.path.join(out, "yaw_curves.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. dolly zoom: size error and depth ratio vs focal length
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    fs = sorted({r["f_equiv_mm"] for r in ok if r["kind"] == "dolly"})
    for model, ls in (("tddfa", "-"), ("meanface", "--")):
        for ax, key, lab in ((axes[0], ("C", "size_error"), "size error at C (fraction)"),
                             (axes[1], ("C", "depth_scale"), "depth ratio at C (<1 flat)"),
                             (axes[2], ("B", "median_abs"), "median |d| at B, mm")):
            ys = [np.median([r[f"{model}_{key[0]}"][key[1]] for r in ok if r["kind"] == "dolly"
                             and r["f_equiv_mm"] == fe]) for fe in fs]
            summary["dolly"].setdefault(f"{model}_{key[0]}_{key[1]}", dict(zip(fs, ys)))
            ax.plot(fs, ys, ls=ls, marker="o", label=model)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(fs, [str(int(x)) for x in fs])
            ax.set_xlabel("focal length, 35 mm equiv. (dolly zoom)")
            ax.set_title(lab, fontsize=9)
            ax.grid(alpha=0.3)
    axes[0].legend()
    fig.savefig(os.path.join(out, "dolly_zoom.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps({"views_ok": len(ok), "views": len(rows)}))


if __name__ == "__main__":
    main()
