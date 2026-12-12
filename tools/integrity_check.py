"""Integrity of the evaluation outputs: every eval file covers every view of its scan, statuses are explicit,
ok rows carry finite metrics. Usage: python tools/integrity_check.py EVAL_ROOT [OUT_JSON]
Prints one line per problem and a summary; exit 1 if any problem.
"""
import glob
import json
import math
import os
import sys


def check(eval_root):
    problems, summary = [], {}
    for meta_p in sorted(glob.glob(os.path.join(eval_root, "*", "meta.json"))):
        scan_dir = os.path.dirname(meta_p)
        scan = os.path.basename(scan_dir)
        views = [v["name"] for v in json.load(open(meta_p))["views"]]
        for f in sorted(glob.glob(os.path.join(scan_dir, "eval*.json"))):
            rows = json.load(open(f))
            name = os.path.basename(f)
            got = [r["view"] for r in rows]
            if sorted(got) != sorted(views):
                problems.append(f"{scan}/{name}: views {len(got)} != meta {len(views)}")
            st = {}
            for r in rows:
                s = r.get("status")
                if not s:
                    problems.append(f"{scan}/{name}/{r.get('view')}: no status")
                    continue
                st[s.split(":")[0]] = st.get(s.split(":")[0], 0) + 1
                if s == "ok":
                    for k, v in r.items():
                        if k.endswith("_C") and isinstance(v, dict):
                            fc = v.get("face", {})
                            x = fc.get("median_abs")
                            if x is None and fc.get("n_pred_in_mask", 0) <= 50:  # too few points: explicit, counted
                                st["ok_sparse_in_mask"] = st.get("ok_sparse_in_mask", 0) + 1
                            elif x is None or not math.isfinite(x):
                                problems.append(f"{scan}/{name}/{r['view']}: {k} face median_abs = {x}")
            summary[f"{scan}/{name}"] = st
    return problems, summary


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    problems, summary = check(sys.argv[1])
    for p in problems:
        print("PROBLEM", p)
    print(json.dumps({"files": len(summary), "problems": len(problems)}))
    if len(sys.argv) == 3:
        json.dump({"problems": problems, "status_counts": summary}, open(sys.argv[2], "w"), indent=1)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
