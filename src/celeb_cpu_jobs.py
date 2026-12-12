"""Job list for the CPU methods of the celebrity photo arm (docs/PROTOCOL_photo_identity_spread.md, P0, A1, A2).

One flat list of images that every method runs on, so all methods see the same files:
- "id":   the primary identities plus the reserve, 40 selected photos each;
- "sib", "twin", "str": one photo per person of each sibling, twin and matched-stranger pair;
- "l0":   rung L0, 3 photos per identity (age ranks 0, 20, 39) x 4 perturbations (mirror, crop scale +5 % and
          -5 %, JPEG quality 75), written as files into OUT/l0_images_PRIVATE.

Usage: python -I src/celeb_cpu_jobs.py --p0 S0_DIR OUT_DIR [N_RESERVE]
Writes OUT/jobs_PRIVATE.json (paths and identity indices: private).
"""
import argparse
import json
import os

import cv2

IMDB = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "biometrics", "imdb-wiki", "version-unverified", "raw", "imdb_crop")
L0_RANKS = (0, 20, 39)
PERTS = ("mirror", "crop_plus5", "crop_minus5", "jpeg75")


def perturb(img, kind):
    h, w = img.shape[:2]
    if kind == "mirror":
        return img[:, ::-1].copy()
    if kind == "crop_plus5":  # 5 % wider field of view, edge pixels replicated
        return cv2.copyMakeBorder(img, int(.025 * h), int(.025 * h), int(.025 * w), int(.025 * w),
                                  cv2.BORDER_REPLICATE)
    if kind == "crop_minus5":
        return img[int(.025 * h):h - int(.025 * h), int(.025 * w):w - int(.025 * w)].copy()
    if kind == "jpeg75":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("s0")
    ap.add_argument("out")
    ap.add_argument("n_reserve", nargs="?", type=int, default=5)
    a = ap.parse_args()
    sel = json.load(open(os.path.join(a.s0, "s0_selection_PRIVATE.json")))
    l0_dir = os.path.join(a.out, "l0_images_PRIVATE")
    os.makedirs(l0_dir, exist_ok=True)
    jobs = []

    def add(**kw):
        kw["j"] = len(jobs)
        jobs.append(kw)
        return kw["j"]

    n_prim = sel["p0"]["n_ids"]
    for ident in sel["identities"][:n_prim + a.n_reserve]:
        for k, (p, age) in enumerate(zip(ident["photos"], ident["ages"])):
            j = add(group="id", id=ident["index"], primary=ident["primary"], rank=k, age=age,
                    path=os.path.join(IMDB, p))
            if k in L0_RANKS:
                img = cv2.imread(os.path.join(IMDB, p))
                for kind in PERTS:
                    f = os.path.join(l0_dir, f"{ident['index']}_{k:02d}_{kind}.png")
                    cv2.imwrite(f, perturb(img, kind))
                    add(group="l0", id=ident["index"], primary=ident["primary"], rank=k, age=age, path=f,
                        pert=kind, src_j=j)
    for g, key in (("sib", "sibling"), ("twin", "twin")):
        for n, pr in enumerate(sel["kin"][key]):
            for side in ("a", "b"):
                q = pr["p" + side]
                add(group=g, pair=n, side=side, age=q["age"], path=os.path.join(IMDB, q["photo"]))
    for n, pr in enumerate(sel["strangers"]):
        for side, q in zip(("a", "b"), pr):
            add(group="str", pair=n, side=side, age=q["age"], path=os.path.join(IMDB, q["photo"]))
    json.dump(jobs, open(os.path.join(a.out, "jobs_PRIVATE.json"), "w"))
    counts = {}
    for j in jobs:
        counts[j["group"]] = counts.get(j["group"], 0) + 1
    print(json.dumps({"jobs": len(jobs), **counts}))


if __name__ == "__main__":
    main()
