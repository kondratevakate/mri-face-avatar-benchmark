"""Face-surface QC for every T1 in a manifest, to choose the cleanest, sharpest scan as the evaluation target
(a fused multi-session reference is ruled out: the SIMON participant ages 29 -> 46 across sessions).

Usage (registration-env): python qc_sessions.py MANIFEST_CSV OUT_CSV
Per scan (index = manifest row, no participant IDs printed):
- voxel_mm3, max_voxel_mm, field_T, manufacturer, age      resolution and scanner
- snr                skin median / background noise SD (MAD, > 15 mm from the head)
- chin_below_nose_mm head extent below the nose tip (coverage of the lower face; <~70 mm cuts the chin)
- nose_margin_vox    anterior field-of-view margin in front of the nose tip (0 = nose clipped)
- chin_falloff       lower-face skin brightness / forehead skin brightness (coil falloff; low = lace at the chin)
- shell_excess       excess of faint signal (0.04-0.15 p99) in a 0-20 mm shell outside the head over the far
                     background rate: pads, headphones, markers, boxes touching or near the skin
- chin_fragments     connected components of the raw threshold mask in the lower-face box (lace)
"""
import csv
import json
import sys

import numpy as np


def qc(path):
    import nibabel as nib
    from scipy import ndimage as ndi

    img = nib.as_closest_canonical(nib.load(path))
    zooms = np.array(img.header.get_zooms()[:3], float)
    d = np.asarray(img.dataobj, np.float32)
    if d.ndim == 4:
        d = d[..., 0]
    d = ndi.gaussian_filter(d, 0.7)
    p99 = float(np.percentile(d, 99))
    raw = d > 0.15 * p99
    m = ndi.binary_closing(raw, iterations=2)
    lab, n = ndi.label(m)
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_fill_holes(m)
    dist_out = ndi.distance_transform_edt(~m, sampling=zooms)
    far = dist_out > 15
    bg = d[far]
    noise = 1.4826 * np.median(np.abs(bg - np.median(bg))) if bg.size > 1000 else np.nan
    shell = m & ~ndi.binary_erosion(m, iterations=3)
    skin = d[shell]
    # nose tip = most anterior head voxel near the midline-ish band
    ys = np.where(m.any((0, 2)))[0]
    y_tip = ys.max()
    xs, zs = np.where(m[:, y_tip, :])
    z_tip = int(np.median(zs))
    z_min = np.where(m.any((0, 1)))[0].min()
    chin_below = (z_tip - z_min) * zooms[2]
    nose_margin = d.shape[1] - 1 - y_tip

    def band_skin(z0, z1):
        z0, z1 = max(int(z0), 0), min(int(z1), d.shape[2])
        sub = shell[:, :, z0:z1].copy()
        sub[:, : y_tip - int(40 / zooms[1]), :] = False  # anterior 40 mm only
        v = d[:, :, z0:z1][sub]
        return float(np.median(v)) if v.size > 50 else np.nan

    mm = 1.0 / zooms[2]
    lower = band_skin(z_tip - 70 * mm, z_tip - 40 * mm)
    forehead = band_skin(z_tip + 40 * mm, z_tip + 70 * mm)
    near = (dist_out > 0) & (dist_out <= 20)
    faint = (d > 0.04 * p99) & (d < 0.15 * p99)
    rate_near = faint[near].mean()
    rate_far = faint[far].mean() if far.any() else np.nan
    zlo, zhi = max(int(z_tip - 75 * mm), 0), max(int(z_tip - 35 * mm), 1)
    box = raw[:, max(y_tip - int(50 / zooms[1]), 0):, zlo:zhi]
    frag = ndi.label(box)[1]
    return {"voxel_mm3": float(np.prod(zooms)), "max_voxel_mm": float(zooms.max()),
            "snr": float(np.median(skin) / noise) if noise and noise > 0 else np.nan,
            "chin_below_nose_mm": float(chin_below), "nose_margin_vox": int(nose_margin),
            "chin_falloff": lower / forehead if forehead else np.nan,
            "shell_excess": float(rate_near - rate_far), "chin_fragments": int(frag)}


def main():
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
    out = []
    for i, r in enumerate(rows):
        try:
            q = qc(r["t1_path"])
            status = "ok"
        except Exception as e:  # noqa: BLE001 - recorded per scan
            q, status = {}, "error:" + type(e).__name__
        out.append({"row": i + 1, "session": r["session_id"], "run": r["run"], "date": r["acquisition_date"],
                    "age": r["age"], "field_T": r["json_field_strength"], "manufacturer": r["manufacturer"],
                    "model": r["man_model_name"], "status": status, **q})
        print(json.dumps({"row": i + 1, "status": status}), flush=True)
    keys = list(dict.fromkeys(k for o in out for k in o))
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
