"""Avatar repeatability on unchanged input (SIMON same-session run-1 / run-2).

For each complete pair, method variant and face region: |e_run1 - e_run2|, where e is the Level C (oracle similarity
ICP) median absolute region error against the scan's own MRI surface, frontal view. Reports the median over pairs
and the per-pair values. Usage: python -I simrt_agg.py <out-eval root> <out json>
"""
import json
import sys
from pathlib import Path
from statistics import median

FRONT = "grid_y+000_p+00_f050"
REGIONS = ["forehead", "temples", "periorbital", "nose", "cheeks", "lips", "chin"]


def level_c(path, variant):
    rows = json.loads(Path(path).read_text())
    for r in rows:
        if r.get("view") == FRONT and r.get("status") == "ok":
            face = r.get(f"{variant}_C", {}).get("face")
            if face:
                return face
    return None


def main(root, out):
    root = Path(root)
    pairs = sorted({p.name[:-3] for p in root.glob("simrt_*_r1")} & {p.name[:-3] for p in root.glob("simrt_*_r2")})
    variants = sorted({f.stem[len("eval_ext-"):] for f in root.glob("simrt_*_r1/eval_ext-*.json")})
    res = {"pairs": pairs, "level": "C", "view": FRONT, "metric": "abs diff of region median_abs error, run-1 vs run-2",
           "methods": {}}
    for v in variants:
        per = {}
        for p in pairs:
            a = level_c(root / f"{p}_r1" / f"eval_ext-{v}.json", v) if (root / f"{p}_r1" / f"eval_ext-{v}.json").exists() else None
            b = level_c(root / f"{p}_r2" / f"eval_ext-{v}.json", v) if (root / f"{p}_r2" / f"eval_ext-{v}.json").exists() else None
            if not a or not b:
                continue
            per[p] = {"face": abs(a["median_abs"] - b["median_abs"]),
                      **{g: abs(a["regions_median_abs"][g] - b["regions_median_abs"][g])
                         for g in REGIONS if g in a["regions_median_abs"] and g in b["regions_median_abs"]}}
        if not per:
            continue
        keys = ["face"] + REGIONS
        res["methods"][v] = {"n_pairs": len(per),
                             "median_over_pairs": {k: median(d[k] for d in per.values() if k in d) for k in keys
                                                   if any(k in d for d in per.values())},
                             "max_over_pairs": {k: max(d[k] for d in per.values() if k in d) for k in keys
                                                if any(k in d for d in per.values())},
                             "per_pair": per}
    Path(out).write_text(json.dumps(res, indent=1))
    for v, m in res["methods"].items():
        mo = m["median_over_pairs"]
        print(f"{v:24s} n={m['n_pairs']} face={mo['face']:.3f} " + " ".join(f"{g[:5]}={mo.get(g, float('nan')):.2f}" for g in REGIONS))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
