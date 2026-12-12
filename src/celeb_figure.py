"""Face-free summary figure of the celebrity photo arm from the saved metrics (no photo, no identity).

A: rank-1 identification of the person from the identity residual, per method, with 95 % intervals and the chance
   level (every method found in ANALYSIS_DIR, LAM included once its metrics file is there).
B: the distance ladder, each method's rungs divided by its own matched-strangers distance so that methods with
   different units and scales share one axis (LAM has no strangers, twins, siblings or perturbed copies, so it
   never enters B).
C: only when SUBSET_DIR is given: rank-1 of every method on the photographs LAM was run on. Not drawn when LAM is
   already in ANALYSIS_DIR (then A carries it on all photographs).
Style follows the paper figures (src/paper_analysis.py): family colour, one marker per method, panel letters only,
capitalised axis names; what the panels show is said in the caption.

Usage: python src/celeb_figure.py ANALYSIS_DIR [SUBSET_DIR] [--png PATH]
Writes ANALYSIS_DIR/photo_arm_summary.png and ANALYSIS_DIR/photo_arm_table.json (the notes and protocol point to
the JSON); --png writes the same figure to PATH as well (e.g. paper/figures/fig_photo_arm.png).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_analysis as pa  # noqa: E402  (FAMILY, FAMILY_STYLE, MARKER, _style: one style for all figures)

# (metrics key, label, paper_analysis method key or None for the 2D baseline); family order as in Fig. 2 and 3
METHODS = [("mediapipe_2d_baseline", "2D landmarks", None), ("tddfa", "3DDFA-V2", "tddfa"), ("deca", "DECA", "deca"),
           ("mica", "MICA", "mica"), ("smirk", "SMIRK", "smirk"), ("gagavatar", "GAGAvatar", "gagavatar"),
           ("uika", "UIKA", "uika"), ("lam", "LAM", "lam")]
LAM_FILES = ("lam", "lam-q4", "lam-q5")  # LAM result folders; exactly one may be present per analysis directory
RUNGS = [("L0_perturbed", "Same\nphoto"), ("L1_same_le1y", "Same,\n≤1 y"), ("L2_same_ge10y", "Same,\n10+ y"),
         ("L3b_twins", "Twins"), ("L3_siblings", "Sib-\nlings"), ("L4_strangers", "Stran-\ngers")]
FIG_SIZE = (7.0, 1.8)  # full text width at the aspect of the slot in the 8-page main text (about 3.9 : 1)
BASELINE_COLOUR = "#8f8d87"  # 2D landmarks: not a 3D method, so no family colour
# Panel B: points without lines (the rungs are categories). Within the FLAME family the methods get distinct
# shades of the family colour, and every method a small horizontal offset, so GAGAvatar (which lies on MICA by
# construction: its geometry is its tracker's FLAME anchors) does not hide MICA.
SHADE = {"DECA": "#0f7a52", "MICA": "#1baf7a", "SMIRK": "#7fd6b0"}


def style(key):
    if key is None:
        return dict(color=BASELINE_COLOUR, marker="P")
    return dict(color=pa.FAMILY_STYLE[pa.FAMILY[key]][0], marker=pa.MARKER[key])


def load_rows(d):
    """Metrics per method label, in METHODS order, for every method whose results exist in d."""
    base = json.load(open(os.path.join(d, "metrics.json")))
    rows = {}
    for key, name, pkey in METHODS:
        if key == "lam":
            found = [f for f in LAM_FILES if os.path.exists(os.path.join(d, f"metrics_{f}.json"))]
            if len(found) > 1:
                raise ValueError(f"{d}: more than one LAM metrics file {found}; keep exactly one")
            if found:
                rows[name] = (json.load(open(os.path.join(d, f"metrics_{found[0]}.json"))), pkey)
        elif key in base:
            rows[name] = (base[key], pkey)
        elif os.path.exists(os.path.join(d, f"metrics_{key}.json")):
            rows[name] = (json.load(open(os.path.join(d, f"metrics_{key}.json"))), pkey)
    return rows


def panel_rank1(ax, rows, xlabel):
    names = list(rows)
    r1 = np.array([rows[n][0]["test1"]["rank1"][:3] for n in names])
    y = np.arange(len(names))
    for i, n in enumerate(names):
        st = style(rows[n][1])
        ax.barh(i, 100 * r1[i, 0], color=SHADE.get(n, st["color"]), height=0.7)
        ax.errorbar(100 * r1[i, 0], i, xerr=[[100 * (r1[i, 0] - r1[i, 1])], [100 * (r1[i, 2] - r1[i, 0])]],
                    color=pa.INK, capsize=2, lw=0.8)
    chance = 100 * rows[names[0]][0]["test1"]["rank1_chance"]  # percent, as in the text (the PI 2026-12-07)
    ax.axvline(chance, color=pa.INK2, ls="--", lw=0.9)
    ax.text(chance + 1.5, -0.5, "Chance", fontsize=6.5, color=pa.INK2, va="bottom", clip_on=False)
    ax.set_yticks(y, names, fontsize=6.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Method")
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def panel_ladder(ax, rows):
    xs = np.arange(len(RUNGS))
    shown = [(n, r, pkey) for n, (r, pkey) in rows.items() if r["ladder_median"].get("L4_strangers")]
    # (no matched strangers, e.g. LAM: cannot be put on this relative axis)
    width = 0.62
    offs = np.linspace(-width / 2, width / 2, len(shown))
    keys, top = [], 100.0
    for (n, r, pkey), dx in zip(shown, offs):
        lad = r["ladder_median"]
        ref = lad["L4_strangers"][0]
        v = np.array([[100 * x / ref for x in lad[k][:3]] if lad.get(k) else [np.nan] * 3 for k, _ in RUNGS])
        st = style(pkey)
        col = SHADE.get(n, st["color"])
        ok = np.isfinite(v[:, 0])
        ax.errorbar(xs[ok] + dx, v[ok, 0], yerr=[v[ok, 0] - v[ok, 1], v[ok, 2] - v[ok, 0]], color=col,
                    marker=st["marker"], ms=3.8, ls="none", capsize=1.2, elinewidth=0.7, mec="white", mew=0.3)
        top = max(top, float(np.nanmax(v[:, 2])))
        keys.append((n, col, st["marker"]))
    for x in xs[:-1] + 0.5:  # light separators between the categories
        ax.axvline(x, color="#ecebe7", lw=0.6, zorder=0)
    ax.axhline(100.0, color=pa.INK2, ls=":", lw=0.9)
    ax.set_xticks(xs, [lab for _, lab in RUNGS], fontsize=6.3, linespacing=0.9)
    ax.set_xlim(-0.5, len(RUNGS) - 0.5)
    ax.set_ylim(0, max(top * 1.04, 195))  # every interval shown in full; room for the key above the data
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("% of the stranger\ndistance")
    ax.set_xlabel("Pair of photographs (same = same person, years apart)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=col, marker=mk, ms=3.8, ls="none", label=n) for n, col, mk in keys]
    ax.legend(handles=handles, loc="upper left", ncol=4, fontsize=5.8, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.2, frameon=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis_dir")
    p.add_argument("subset_dir", nargs="?", help="folder with every method on the photographs LAM was run on")
    p.add_argument("--png", help="also write the figure here (e.g. paper/figures/fig_photo_arm.png)")
    a = p.parse_args()
    d = a.analysis_dir
    rows = load_rows(d)
    srows = load_rows_subset(a.subset_dir) if a.subset_dir and "LAM" not in rows else None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pa._style(plt)
    n_people = rows[next(iter(rows))][0]["n_identities"]
    n_photos = max(r["n_photos"] for r, _ in rows.values())
    fig = plt.figure(figsize=FIG_SIZE)
    bottom, height = 0.33, 0.55
    if srows:
        ax_a = fig.add_axes([0.155, bottom, 0.18, height])
        ax_b = fig.add_axes([0.43, bottom, 0.29, height])
        ax_c = fig.add_axes([0.85, bottom, 0.12, height])
    else:
        ax_a = fig.add_axes([0.155, bottom, 0.28, height])
        ax_b = fig.add_axes([0.56, bottom, 0.42, height])  # room for the % label (2026-12-07)
    panel_rank1(ax_a, rows, f"Photos matched to the same person (%)\n({n_photos} photos, {n_people} people)")
    panel_ladder(ax_b, rows)
    letters = [(0.005, "A"), (ax_b.get_position().x0 - 0.075, "B")]
    if srows:
        any_row = srows[next(iter(srows))][0]
        panel_rank1(ax_c, srows, f"Same, {any_row['n_photos']} photos\nof {any_row['n_identities']} people")
        ax_c.set_ylabel("")
        letters.append((0.745, "C"))
    for x, letter in letters:
        fig.text(x, bottom + height + 0.02, letter, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(os.path.join(d, "photo_arm_summary.png"), dpi=300)
    if a.png:
        fig.savefig(a.png, dpi=300)
    plt.close(fig)
    table = {}
    for n, (r, _) in rows.items():
        lad = r["ladder_median"]
        ref = lad["L4_strangers"][0] if lad.get("L4_strangers") else None
        table[n] = {"rank1": r["test1"]["rank1"][:3], "between_over_within": r["spread"]["d_ratio_c_over_b"][:3],
                    "ladder": {k: (lad[k][:3] if lad.get(k) else None) for k, _ in RUNGS},
                    "ladder_relative_to_strangers": {k: (round(lad[k][0] / ref, 3) if ref and lad.get(k) else None)
                                                     for k, _ in RUNGS},
                    "n_photos": r["n_photos"]}
    if srows:
        table["lam_subset"] = {n: {"rank1": r["test1"]["rank1"][:3],
                                   "between_over_within": r["spread"]["d_ratio_c_over_b"][:3],
                                   "n_photos": r["n_photos"], "n_identities": r["n_identities"]}
                               for n, (r, _) in srows.items()}
    json.dump(table, open(os.path.join(d, "photo_arm_table.json"), "w"), indent=1)
    print(json.dumps({n: [t["rank1"][0], t["ladder_relative_to_strangers"]] for n, t in table.items()
                      if n != "lam_subset"}))


def load_rows_subset(sub):
    """Every method on the LAM photographs: the subset folder has one metrics file per method, no metrics.json."""
    rows = {}
    for key, name, pkey in METHODS:
        files = [f"metrics_{f}.json" for f in (LAM_FILES if key == "lam" else (key,))]
        found = [f for f in files if os.path.exists(os.path.join(sub, f))]
        if len(found) > 1:
            raise ValueError(f"{sub}: more than one metrics file for {name}: {found}")
        if found:
            rows[name] = (json.load(open(os.path.join(sub, found[0]))), pkey)
    if not rows:
        raise ValueError(f"{sub}: no metrics files")
    return rows


if __name__ == "__main__":
    main()
