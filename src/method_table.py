"""Aggregate saved face-masked evaluations without rerunning reconstruction.

All paths, model keys, controls, bootstrap settings, and the noise floor are
explicit. Scan-cluster uncertainty is conditional on these scans, not people.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau


def read_inputs(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    spec = json.loads(manifest_path.read_text())
    rows, provenance, seen = [], [], set()
    for item in spec["inputs"]:
        path = (manifest_path.parent / item["path"]).resolve()
        provenance.append({"path": item["path"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for row in json.loads(path.read_text()):
            key = (item["method"], item["scan"], row["view"])
            if key in seen:
                raise ValueError(f"Duplicate method/scan/view: {key}")
            seen.add(key)
            out = {"method": item["method"], "scan": item["scan"], "view": row["view"],
                   "status": row["status"], "kind": row["kind"], "yaw": row["yaw"],
                   "pitch": row["pitch"], "f_equiv_mm": row["f_equiv_mm"], "metrics": {}}
            for level in ("A", "B", "C"):
                face = row.get(f'{item["model"]}_{level}', {}).get("face", {})
                if row["status"] == "ok" and face.get("median_abs") is not None:
                    out["metrics"][level] = face
            rows.append(out)
    return spec, rows, provenance


def scan_values(records, field):
    scans = sorted({r["scan"] for r in records})
    return np.array([np.median([r["value"][field] for r in records if r["scan"] == scan
                               and r["value"].get(field) is not None])
                     for scan in scans
                     if any(r["scan"] == scan and r["value"].get(field) is not None for r in records)])


def estimate(values, *, n_boot, confidence, rng):
    values = np.asarray(values, float)
    if n_boot < 1 or not 0 < confidence < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid bootstrap settings or values")
    if not len(values):
        return {"estimate": None, "ci": None, "n_scans": 0}
    point = float(np.median(values))
    if len(values) < 2:
        return {"estimate": point, "ci": None, "n_scans": 1}
    samples = rng.choice(values, (n_boot, len(values)), replace=True)
    alpha = (1 - confidence) / 2
    ci = np.quantile(np.median(samples, axis=1), [alpha, 1-alpha])
    return {"estimate": point, "ci": ci.tolist(), "n_scans": len(values)}


def selected(row, selection):
    if selection == "all":
        return True
    if selection == "frontal":
        return row["kind"] == "grid" and row["yaw"] == 0 and row["pitch"] == 0 and row["f_equiv_mm"] == 50
    raise ValueError("selection must be all or frontal")



def regional_estimates(records, regions, *, n_boot, confidence, seed):
    """Keep missing regions missing; bootstrap scans, never vertices or views.

    A separate random generator preserves the established whole-face and H3
    streams when regional summaries are added or their order changes.
    """
    result = {}
    for name in regions:
        extracted = [{"scan": r["scan"], "value": {"region": r["value"].get(
            "regions_median_abs", {}).get(name)}} for r in records]
        rng = np.random.default_rng(seed)
        metric = estimate(scan_values(extracted, "region"), n_boot=n_boot,
                          confidence=confidence, rng=rng)
        metric["n_views"] = sum(r["value"]["region"] is not None for r in extracted)
        result[name] = metric
    return result


def aggregate(rows, spec, *, selection, n_boot, confidence, seed, noise_floor):
    if not np.isfinite(noise_floor) or noise_floor < 0:
        raise ValueError("noise_floor must be nonnegative")
    rng = np.random.default_rng(seed)
    methods = spec["methods"]
    regions = spec["regions"]  # required; never infer anatomy from available scores
    if set(methods) != {r["method"] for r in rows}:
        raise ValueError("Manifest methods must equal loaded methods")
    chosen = [r for r in rows if selected(r, selection)]
    summaries = []
    pairs = []
    for level in ("A", "B", "C"):
        good = {m: {(r["scan"], r["view"]): r for r in chosen
                    if r["method"] == m and level in r["metrics"]} for m in methods}
        common = set.intersection(*(set(good[m]) for m in methods))
        for subset in ("own", "common"):
            for method in methods:
                data = good[method]
                keys = set(data) if subset == "own" else common
                records = [{"scan": s, "value": data[(s,v)]["metrics"][level]} for s,v in sorted(keys)]
                status_rows = [r for r in chosen if r["method"] == method]
                metric = estimate(scan_values(records, "median_abs"), n_boot=n_boot, confidence=confidence, rng=rng)
                complete = estimate(scan_values(records, "completeness_frac_within"), n_boot=n_boot,
                                    confidence=confidence, rng=rng)
                summaries.append({"method": method, "level": level, "subset": subset,
                                  "selection": selection, "n_views": len(keys),
                                  "n_available_trials": len(status_rows),
                                  "n_status_ok": sum(r["status"] == "ok" for r in status_rows),
                                  "expected_trials": len(spec["expected_scans"]) * (50 if selection == "all" else 1),
                                  "scans": sorted({s for s,v in keys}),
                                  "median_abs_mm": metric, "completeness": complete,
                                  "regions_median_abs_mm": regional_estimates(
                                      records, regions, n_boot=n_boot, confidence=confidence,
                                      seed=seed) if level == "C" else {}})
        if level == "C":
            for method, control in spec["controls"].items():
                keys = set(good[method]) & set(good[control])
                # Positive method-minus-control is worse. A personalization gain
                # exceeding the floor requires the entire CI below -floor.
                rec = [{"scan": s, "value": {"delta": good[method][s,v]["metrics"][level]["median_abs"]
                                           - good[control][s,v]["metrics"][level]["median_abs"]}}
                       for s,v in sorted(keys)]
                delta = estimate(scan_values(rec, "delta"), n_boot=n_boot, confidence=confidence, rng=rng)
                supported = delta["ci"] is not None and delta["ci"][1] < -noise_floor
                pairs.append({"method": method, "control": control, "selection": selection,
                              "n_matched_views": len(keys), "method_minus_control_mm": delta,
                              "noise_floor_mm": noise_floor, "h3_supported": supported,
                              "interpretation": "conditional scan-cluster CI; control semantics in manifest"})
    rankings = []
    ranked = spec["rank_methods"]
    for a,b in (("A","B"),("A","C"),("B","C")):
        eligible = [m for m in ranked if all(any(r["method"] == m and lev in r["metrics"]
                                               for r in chosen) for lev in (a,b))]
        lookup = {(r["method"],r["scan"],r["view"]):r for r in chosen}
        sets = [{(r["scan"],r["view"]) for r in chosen if r["method"] == m
                 and a in r["metrics"] and b in r["metrics"]} for m in eligible]
        keys = set.intersection(*sets) if sets else set()
        values = []
        for lev in (a,b):
            values.append([float(np.median(scan_values(
                [{"scan":s,"value":lookup[m,s,v]["metrics"][lev]} for s,v in sorted(keys)],"median_abs")))
                for m in eligible] if keys else [])
        tau = float(kendalltau(*values).statistic) if len(eligible)>1 and keys else float("nan")
        rankings.append({"levels":[a,b],"methods":eligible,"n_matched_views":len(keys),
                         "tau_b":tau if np.isfinite(tau) else None,
                         "note":"exploratory; MICA A is under investigation" if a=="A"
                                else "same scan/view support for both levels and all ranked methods"})
    return {"selection":selection,"summaries":summaries,"h3":pairs,"rankings":rankings}


def output_directory(data_root, output):
    root, out = Path(data_root).resolve(), Path(output).resolve()
    repository = Path(__file__).resolve().parents[1]
    if out == repository or repository in out.parents:
        raise ValueError("Analysis outputs must stay outside the Git repository")
    if out == root or root not in out.parents:
        raise ValueError("Output must be a subdirectory of the explicit data root")
    out.mkdir(parents=True, exist_ok=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest","data-root","out"):
        parser.add_argument("--"+flag, required=True)
    parser.add_argument("--n-bootstrap", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--noise-floor-mm", type=float, required=True)
    args = parser.parse_args()
    spec, rows, provenance = read_inputs(args.manifest)
    results = [aggregate(rows,spec,selection=sel,n_boot=args.n_bootstrap,
                         confidence=args.confidence,seed=args.seed,noise_floor=args.noise_floor_mm)
               for sel in ("frontal","all")]
    out = output_directory(args.data_root,args.out)
    result = {"schema":"method-table-v2","settings":vars(args),
              "manifest_sha256":hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
              "provenance":provenance,
              "control_semantics":spec["control_semantics"],"results":results}
    (out/"method_table.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (out/"method_table.csv").open("w",newline="") as handle:
        fields = ["selection","subset","level","method","n_scans","n_views","median_abs_mm","ci_low","ci_high"]
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader()
        for result in results:
            for row in result["summaries"]:
                metric=row["median_abs_mm"]; ci=metric["ci"] or [None,None]
                writer.writerow({k:row[k] for k in ("selection","subset","level","method","n_views")} |
                                {"n_scans":metric["n_scans"],"median_abs_mm":metric["estimate"],
                                 "ci_low":ci[0],"ci_high":ci[1]})
    print(json.dumps({"outputs":["method_table.json","method_table.csv"],"n_input_records":len(provenance), "n_unique_source_files":len({p["path"] for p in provenance})}))


if __name__ == "__main__":
    main()
