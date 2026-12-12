"""Copy a GPU bundle's predictions into the evaluation scan dirs and derive the control variants.

Usage: python tools/copy_preds.py BUNDLE OUT_ROOT METHOD [METHOD ...]
For every scan in BUNDLE that has OUT_ROOT/<scan>/meta.json and BUNDLE/<scan>/pred_<method>:
  OUT_ROOT/<scan>/pred_<method>          the prediction as is (V = the method's main geometry)
  OUT_ROOT/<scan>/pred_<method>_mean     V := V_mean (mean-face control), only if the method writes V_mean
  OUT_ROOT/<scan>/pred_<method>_op05     V := V_op05 (opacity >= 0.5 sensitivity), only if it writes V_op05
Existing target dirs are replaced, so stale pilot stubs never survive. Views whose status is not "ok" are copied
unchanged into every variant (the failure is the method's, not the control's to hide).
"""
import os
import shutil
import sys

import numpy as np

VARIANTS = (("", None), ("_mean", "V_mean"), ("_op05", "V_op05"))


def copy_method(bundle, out_root, method):
    done = {}
    for scan in sorted(os.listdir(bundle)):
        src = os.path.join(bundle, scan, f"pred_{method}")
        if not os.path.isdir(src) or not os.path.exists(os.path.join(out_root, scan, "meta.json")):
            continue
        files = sorted(f for f in os.listdir(src) if f.endswith(".npz"))
        loaded = {f: dict(np.load(os.path.join(src, f))) for f in files}
        keys = set().union(*(z.keys() for z in loaded.values())) if loaded else set()
        for suf, key in VARIANTS:
            if key is not None and key not in keys:
                continue
            dst = os.path.join(out_root, scan, f"pred_{method}{suf}")
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            for f, z in loaded.items():
                z = dict(z)
                if key is not None and str(z["status"]) == "ok":
                    if key not in z:
                        raise SystemExit(f"{scan}/{f}: status ok but no {key}")
                    z["V"] = z[key]
                np.savez_compressed(os.path.join(dst, f), **z)
            done[f"{scan}/{method}{suf}"] = len(loaded)
    return done


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    bundle, out_root = sys.argv[1], sys.argv[2]
    for m in sys.argv[3:]:
        for k, n in copy_method(bundle, out_root, m).items():
            print(k, n, flush=True)


if __name__ == "__main__":
    main()
