"""QC sheets for gradnl_patches.py output (private data folder only; MRI-derived, never into git).

Sheet 1 (tissue_qc.png): reference T1 slices with the tissue classes and the patch centres, to check the skull
strip and the class definitions by eye.
Sheet 2 (residual_vs_distance.png): per session, patch residual |u| against the distance of the patch to the
session's world origin (scanner reference point) and, as the competing explanation, to the session's head centre;
colours = tissue class. GNL predicts growth with the isocentre distance and a scanner dependence.

Usage: python gradnl_qc.py RUN_DIR SCANNERS_CSV
RUN_DIR may hold per-row subfolders row_<r>/ (one gradnl_patches process per row); they are merged first.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
CLASSES = ("brain", "skull", "face_bone", "face_skin")
COLORS = {"brain": "#4C78A8", "skull": "#E45756", "face_bone": "#F2A900", "face_skin": "#54A24B"}


def tissue_sheet(run, ref_t1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    t = np.load(os.path.join(run, "tissue_ref.npz"))
    import SimpleITK as sitk
    a = sitk.GetArrayFromImage(sitk.ReadImage(ref_t1)).astype(np.float32)  # z, y, x (SimpleITK order)
    allc = np.vstack([t[f"centres_{c}"] for c in CLASSES])
    cz, cy, cx = [int(np.median(allc[:, i])) for i in range(3)]
    fb = t["centres_face_bone"]
    fz, fy = int(np.median(fb[:, 0])), int(np.median(fb[:, 1]))
    fx = int(np.percentile(fb[:, 2], 20))  # paramedian sagittal through the maxilla / orbit floor

    def view(name, axis, k):
        sl = (lambda m: m[k]) if axis == 0 else (lambda m: m[:, k]) if axis == 1 else (lambda m: m[:, :, k])
        return name, sl, axis, k
    views = [view("axial z", 0, cz), view("coronal y", 1, cy), view("sagittal x", 2, cx),
             view("face axial z", 0, fz), view("face coronal y", 1, fy), view("face sagittal x", 2, fx)]
    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    for vi, (name, sl, ax_i, k) in enumerate(views):
        col = vi % 3
        for r2, show_cent in enumerate((False, True)):
            row = 2 * (vi // 3) + r2
            ax = axes[row, col]
            ax.imshow(sl(a), cmap="gray", origin="lower")
            for c in CLASSES:
                m = sl(t[f"mask_{c}"])
                ov = np.zeros(m.shape + (4,))
                ov[m] = matplotlib.colors.to_rgba(COLORS[c], 0.45)
                ax.imshow(ov, origin="lower")
            ax.contour(sl(t["brain_mask"]).astype(float), [0.5], colors="cyan", linewidths=0.6)
            for c in ("skull", "face_bone"):  # region the patch metric sees (v5 and later)
                if f"region_{c}" in t.files and sl(t[f"region_{c}"]).any():
                    ax.contour(sl(t[f"region_{c}"]).astype(float), [0.5], colors=COLORS[c], linewidths=0.5,
                               linestyles="dashed")
            if show_cent:
                for c in CLASSES:
                    p = t[f"centres_{c}"]
                    near = np.abs(p[:, ax_i] - k) <= 7
                    q = np.delete(p[near], ax_i, axis=1)
                    ax.scatter(q[:, 1], q[:, 0], s=18, c=COLORS[c], edgecolors="k", linewidths=0.4)
            ax.set_title(f"{name}={k}" + (" + patch centres within 7 vox" if show_cent else ""), fontsize=9)
            ax.axis("off")
    handles = [matplotlib.patches.Patch(color=COLORS[c], label=f"{c} ({len(t['centres_' + c])} patches)")
               for c in CLASSES] + [matplotlib.lines.Line2D([], [], color="cyan", label="brain mask (skull strip)")]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    fig.suptitle(f"Reference session tissue classes ({t['config']}); patches are spheres r=12 mm", fontsize=11)
    fig.savefig(os.path.join(run, "tissue_qc.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)


def scanner_lookup(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out.setdefault((int(r["session"]), int(r["run"])), r)
    return out


def residual_sheet(run, scanners):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = {r["row"]: r for r in json.load(open(os.path.join(run, "gradnl.json"))) if r["status"] == "ok"}
    rows = sorted(summ)
    fig, axes = plt.subplots(2, len(rows), figsize=(3.2 * len(rows), 6.6), sharey=True, squeeze=False)
    stats = []
    for j, row in enumerate(rows):
        z = np.load(os.path.join(run, f"patches_{row}.npz"))
        s = summ[row]
        sc = scanners.get((s["session"], s["run"]), {})
        ok = z["ok"]
        un = np.linalg.norm(z["u"], axis=1)
        d_iso = np.linalg.norm(z["x_ses"], axis=1)
        d_head = np.linalg.norm(z["x_ses"] - z["head_centre_ses"], axis=1)
        for i, (d, lab) in enumerate(((d_iso, "distance to world origin (mm)"), (d_head, "distance to head centre (mm)"))):
            ax = axes[i, j]
            for ci, c in enumerate(CLASSES):
                m = ok & (z["cls"] == ci)
                ax.scatter(d[m], un[m], s=7, c=COLORS[c], label=c)
            ax.set_xlabel(lab, fontsize=8)
            ax.set_ylim(0, 4)
            ax.grid(alpha=0.3)
        hdr = "native" if sc.get("header_native") == "True" else "origin?"
        axes[0, j].set_title(f"row {row} ses {s['session']}\n{sc.get('manufacturer', '')[:7]} {s['model']}"
                             f" {sc.get('field_T', '')}T\nGNL corr: {sc.get('distortion_correction', '?')}; {hdr}",
                             fontsize=8)
        rec = {"row": row, "session": s["session"], "model": s["model"],
               "correction": sc.get("distortion_correction", "?"),
               "origin_to_head_mm": sc.get("origin_to_head_centre_mm", "?")}
        for ci, c in enumerate(CLASSES):
            m = ok & (z["cls"] == ci)
            rec[f"{c}_median_mm"] = round(float(np.median(un[m])), 2) if m.any() else None
            rec[f"{c}_ok"] = round(float(m.sum() / max(1, (z["cls"] == ci).sum())), 2)
        bone = ok & np.isin(z["cls"], [0, 1, 2])
        if bone.sum() > 10:
            rec["spearman_iso"] = round(_spearman(d_iso[bone], un[bone]), 2)
            rec["spearman_head"] = round(_spearman(d_head[bone], un[bone]), 2)
            A, b, r_aff = affine_fit(z["p_ref"][bone], z["u"][bone])
            rec["affine_scale_pct"] = round(100 * float(np.trace(A)) / 3, 3)
            rec["affine_A"] = np.round(A, 5).tolist()
            ra = np.linalg.norm(r_aff, axis=1)
            rec["after_affine_median_mm"] = round(float(np.median(ra)), 2)
            rec["after_affine_spearman_iso"] = round(_spearman(d_iso[bone], ra), 2)
            rec["after_affine_spearman_head"] = round(_spearman(d_head[bone], ra), 2)
            # skin is never in the fit: its after-affine residual is facial change + skin noise
            sk = ok & (z["cls"] == 3)
            if sk.any():
                rs = z["u"][sk] - (z["p_ref"][sk] @ A.T + b)
                rec["face_skin_after_affine_median_mm"] = round(float(np.median(np.linalg.norm(rs, axis=1))), 2)
        stats.append(rec)
    axes[0, 0].set_ylabel("|residual shift| (mm)")
    axes[1, 0].set_ylabel("|residual shift| (mm)")
    axes[0, 0].legend(fontsize=7, markerscale=2)
    fig.suptitle("Local residual after the rigid cranium registration, per tissue (top: vs scanner origin; "
                 "bottom: vs head centre)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(run, "residual_vs_distance.png"), dpi=90)
    plt.close(fig)
    json.dump(stats, open(os.path.join(run, "residual_stats.json"), "w"), indent=1)
    return stats


def affine_fit(p, u):
    """Least squares u = A p + b over patches (p centred on its mean for conditioning). A carries the linear part
    of the residual (scale, shear, small rotation); trace(A)/3 = isotropic scale - 1. Returns A, b, residual."""
    p = np.asarray(p, float)
    pc = p.mean(0)
    X = np.c_[p - pc, np.ones(len(p))]
    coef, *_ = np.linalg.lstsq(X, np.asarray(u, float), rcond=None)
    A = coef[:3].T
    b = coef[3] - A @ pc
    return A, b, np.asarray(u, float) - (p @ A.T + b)


def _spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def merge_rows(run):
    """Merge RUN_DIR/row_<r>/ outputs of parallel gradnl_patches processes into RUN_DIR (gradnl.json,
    patches_<r>.npz, tissue_ref.npz). All rows must share one patch config and one patch plan."""
    import shutil
    subs = sorted(d for d in glob.glob(os.path.join(run, "row_*")) if os.path.isdir(d))
    if not subs:
        return
    summ, plan = [], None
    for d in subs:
        j = os.path.join(d, "gradnl.json")
        if not os.path.exists(j):
            raise FileNotFoundError(f"{d} has no gradnl.json (row not finished)")
        summ += json.load(open(j))
        t = np.load(os.path.join(d, "tissue_ref.npz"))
        key = (str(t["config"]), *[t[f"centres_{c}"].tobytes() for c in CLASSES])
        if plan is not None and key != plan:
            raise ValueError(f"{d}: patch config or centres differ from the other rows")
        plan = key
        for f in glob.glob(os.path.join(d, "patches_*.npz")):
            if not f.endswith(".partial.npz"):
                shutil.copy2(f, run)
    shutil.copy2(os.path.join(subs[0], "tissue_ref.npz"), run)
    json.dump(summ, open(os.path.join(run, "gradnl.json"), "w"), indent=1)


def main():
    import ageing_delta as ad
    run, scan_csv = sys.argv[1], sys.argv[2]
    merge_rows(run)
    tissue_sheet(run, ad.t1_path(ad.REF_ROW)[0])
    for r in residual_sheet(run, scanner_lookup(scan_csv)):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
