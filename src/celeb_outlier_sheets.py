"""Within-person outlier sheets for the label check (amendment A4/A5): who is removed, who is kept.

Per identity one row: 3 typical photos (highest ArcFace identity score), the 6 photos with the lowest identity
score, and the 3 photos whose 3DDFA identity residual is farthest from the person's other photos (median pair
distance). Every tile shows tile number, age, identity score and status: K = excluded by the PI, A = excluded
automatically, r = on the review list, blank = kept.

Usage (system Python): python src/celeb_outlier_sheets.py --p0 CPU_DIR
Writes CPU_DIR/labels/outliers_NN_PRIVATE.png (photos of real people: private) and outliers_PRIVATE.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from celeb_analysis import load_tddfa, dist_rows  # noqa: E402
from celeb_label_checks import loo_median_score, ID_AUTO, ID_REVIEW  # noqa: E402

T, ROWS = 150, 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    a = ap.parse_args()
    import cv2
    lab = os.path.join(a.cpu, "labels")
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    z = np.load(os.path.join(lab, "arcface_PRIVATE.npz"))
    idx, E = z["j"], z["E"]
    excl = {e["j"]: e["reason"] for e in json.load(open(os.path.join(lab, "exclusions_PRIVATE.json")))["exclude"]}
    who = np.array([jobs[j]["id"] for j in idx])
    tile = np.array([jobs[j]["rank"] + 1 for j in idx])
    age = np.array([jobs[j]["age"] for j in idx])
    R = load_tddfa(a.cpu)["R"]

    def cell(k, score, extra="", col=(0, 0, 0)):
        img = cv2.imread(jobs[idx[k]]["path"])
        s = T / max(img.shape[:2])
        im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        c = np.full((T + 20, T, 3), 255, np.uint8)
        c[20:20 + im.shape[0], :im.shape[1]] = im
        r = excl.get(int(idx[k]), "")
        st = "K" if r.startswith("kate") else "A" if r.startswith("auto") else \
            "r" if ID_AUTO <= score < ID_REVIEW else ""
        colr = (0, 0, 255) if st in ("K", "A") else (200, 0, 0) if st == "r" else col
        cv2.putText(c, f"{tile[k]} a{age[k]} {score:.2f}{extra} {st}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    colr, 1)
        return c
    rows, rec = [], {}
    for w in dict.fromkeys(who):
        m = np.where(who == w)[0]
        sc = loo_median_score(E[m] @ E[m].T)
        D = dist_rows(R, idx[m], idx[m])
        geo = np.array([np.median(np.delete(D[i], i)) for i in range(len(m))])
        o = np.argsort(sc)
        typ, low, far = o[::-1][:3], o[:6], np.argsort(-geo)[:3]
        sep = np.full((T + 20, 8, 3), 0, np.uint8)
        lab_ = np.full((T + 20, 44, 3), 255, np.uint8)
        cv2.putText(lab_, w, (2, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        rows.append(np.hstack([lab_] + [cell(m[i], sc[i]) for i in typ] + [sep]
                              + [cell(m[i], sc[i]) for i in low] + [sep]
                              + [cell(m[i], sc[i], f" g{geo[i]:.2f}") for i in far]))
        rec[w] = {"lowest_identity": [[int(tile[m[i]]), int(age[m[i]]), round(float(sc[i]), 2)] for i in low],
                  "farthest_shape": [[int(tile[m[i]]), int(age[m[i]]), round(float(geo[i]), 2),
                                      round(float(sc[i]), 2)] for i in far],
                  "shape_median_mm": round(float(np.median(geo)), 2)}
    head = np.full((26, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, "3 typical | 6 lowest identity score | 3 farthest 3DDFA shape.  tile, age, score, "
                "K=the PI excluded, A=auto excluded, r=review", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    n = 0
    for i in range(0, len(rows), ROWS):
        cv2.imwrite(os.path.join(lab, f"outliers_{n:02d}_PRIVATE.png"), np.vstack([head] + rows[i:i + ROWS]))
        n += 1
    json.dump(rec, open(os.path.join(lab, "outliers_PRIVATE.json"), "w"), indent=1)
    print(json.dumps({"sheets": n, "size": [int(rows[0].shape[1]), int(26 + ROWS * (T + 20))]}))


if __name__ == "__main__":
    main()
