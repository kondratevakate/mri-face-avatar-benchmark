"""Per-vertex error maps of each method, drawn on the method's own mean template (no participant's face).

Usage: python error_maps.py OUT_DIR SCAN_DIR [SCAN_DIR ...]
For each method with level-C maps (eval_maps*.npz written by evaluate.py) and a fixed vertex count, the signed
distance of every predicted vertex to the MRI skin (level C) is pooled over scans and over the central views
(|yaw| <= 30, |pitch| <= 15, grid at 50 mm): median |d| and median signed d per vertex. The template is the method's
V_mean (mean shape) on the frontal view of the first scan; FLAME methods without V_mean (DECA, MICA, SMIRK) use the
GAGAvatar FLAME mean, same 5023-vertex order. Colours outside the evaluation face mask (scalp, neck, ears) are shown
but are not part of the reported metric. Writes OUT_DIR/error_map_<method>.png and error_maps.json (per-vertex
medians are not saved: summary percentiles only).
"""
import glob
import json
import os
import re
import sys

import numpy as np

CENTRAL = re.compile(r"^grid_y[+-]0([03]0|15)_p[+-](00|15)_f050$")
FRONT = "grid_y+000_p+00_f050"
TEMPLATE_FROM = {"deca": "gagavatar", "mica": "gagavatar", "smirk": "gagavatar"}
LABEL = {"tddfa": "3DDFA_V2", "deca": "DECA", "mica": "MICA", "smirk": "SMIRK", "gagavatar": "GAGAvatar",
         "uika": "UIKA", "lam": "LAM-20K", "flexavatar": "FlexAvatar"}


def pooled(scans, method):
    """{vertex count: list of per-view signed maps} for method over scans, central views only."""
    out = []
    for s in scans:
        for f in glob.glob(os.path.join(s, "eval_maps*.npz")):
            z = np.load(f)
            for k in z.files:
                m, sep, view = k.partition("_C__")
                if sep and m == method and CENTRAL.match(view):
                    out.append(z[k].astype(np.float32))
    return out


def template(scans, method):
    src = TEMPLATE_FROM.get(method, method)
    pdir = "tddfa" if src == "tddfa" else f"pred_{src}"
    for s in scans:
        p = os.path.join(s, pdir, FRONT + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            if str(z["status"]) == "ok" and "V_mean" in z.files:
                return z["V_mean"].astype(np.float32)
    return None


def draw(path, T, ad, sd, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = np.argsort(T[:, 2])  # image space, z toward the viewer: draw far points first
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 4))
    for ax, v, cm, lim, lab in ((axs[0], ad, "magma_r", (0, 6), "median |d| mm"),
                                (axs[1], sd, "RdBu_r", (-5, 5), "median signed d mm (+ outside the skin)")):
        sc = ax.scatter(T[o, 0], -T[o, 1], c=v[o], s=0.6 if len(T) > 20000 else 2, cmap=cm, vmin=lim[0], vmax=lim[1],
                        linewidths=0)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.colorbar(sc, ax=ax, shrink=0.75, label=lab)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out, scans = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    summ = {}
    for m in LABEL:
        maps = pooled(scans, m)
        T = template(scans, m)
        if not maps or T is None:
            summ[m] = {"status": "no maps" if not maps else "no template"}
            continue
        maps = [x for x in maps if len(x) == len(T)]
        if not maps:
            summ[m] = {"status": "vertex count differs from template"}
            continue
        M = np.stack(maps)
        ad, sd = np.median(np.abs(M), 0), np.median(M, 0)
        n_scans = sum(1 for s in scans if any(
            k.partition("_C__")[0] == m for f in glob.glob(os.path.join(s, "eval_maps*.npz")) for k in np.load(f).files))
        draw(os.path.join(out, f"error_map_{m}.png"), T, ad, sd,
             f"{LABEL[m]}: level C error per vertex, {len(maps)} views from {n_scans} scans "
             f"(|yaw|<=30, |pitch|<=15); drawn on the method's mean template")
        summ[m] = {"status": "ok", "n_views": len(maps), "n_scans": n_scans,
                   "abs_p50_p90": [float(np.median(ad)), float(np.quantile(ad, 0.9))],
                   "signed_p10_p50_p90": [float(np.quantile(sd, q)) for q in (0.1, 0.5, 0.9)]}
    json.dump(summ, open(os.path.join(out, "error_maps.json"), "w"), indent=1)
    print(json.dumps({k: v["status"] for k, v in summ.items()}))


if __name__ == "__main__":
    main()
