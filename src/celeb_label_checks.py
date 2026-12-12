"""Automatic label-noise checks for the identity photos, validated against the PI's manual marks (amendment A4).

Two checks; neither uses the geometry of any evaluated avatar method:
- identity: ArcFace (insightface buffalo_l, w600k_r50; non-commercial research licence) embedding of the photo,
  aligned with five points taken from the MediaPipe landmarks; score = median cosine similarity to the other
  photos of the same identity (leave-one-out, median so that a few wrong photos cannot move the reference).
  Below ID_AUTO the photo is excluded; between ID_AUTO and ID_REVIEW it goes on the PI's review sheet.
- duplicate: for pairs of one identity with cosine above DUP_COS, the normalised cross-correlation (NCC) of the
  blurred, aligned grey crops. At or above NCC_AUTO it is the same image and the later tile is excluded; between
  NCC_REVIEW and NCC_AUTO the pair (usually two frames of one event) goes on the review sheet and is kept.

A third check, the anisotropy of the affine map from the identity's median landmark shape ("stretch"), did not
detect the stretched photo the PI marked (I23 tile 7: 1.05, flagged others instead), so it is reported and not used.
Heavy make-up, drawings and odd photos are not detected by any check: those stay manual.

Usage (system Python with onnxruntime): python src/celeb_label_checks.py --p0 CPU_DIR
Reads jobs_PRIVATE.json, mediapipe_PRIVATE.npz, labels_kate_PRIVATE.json. Writes CPU_DIR/labels/:
arcface_PRIVATE.npz (cache), exclusions_PRIVATE.json (the list the analysis uses: the PI's marks plus automatic
ones, with reasons), review_PRIVATE.png (the PI only) and summary.json (counts, validation against her marks).
"""
import argparse
import json
import os

import numpy as np

ARC = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET") + r"\projects\identity-ladder-metric\models\insightface-buffalo-l\extracted\w600k_r50.onnx"
# insightface ArcFace 112 x 112 template: image-left eye, image-right eye, nose tip, mouth left, mouth right
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                     [70.7299, 92.2041]], np.float64)
MP5 = ((33, 133), (362, 263), (1, 1), (61, 61), (291, 291))  # MediaPipe landmark pairs averaged to the 5 points
ID_AUTO, ID_REVIEW = 0.25, 0.37   # unmarked photos: 1st percentile of the score is 0.365
DUP_COS, NCC_AUTO, NCC_REVIEW = 0.85, 0.99, 0.97  # the PI's duplicate pair (I04 31+32) has NCC 0.999


def five_points(L):
    return np.array([0.5 * (L[a, :2] + L[b, :2]) for a, b in MP5], np.float64)


def similarity_2d(src, dst):
    """2 x 3 matrix of the least-squares similarity src -> dst."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return np.c_[s * R, md - s * R @ ms]


def anisotropy(ref, pts):
    """Ratio of singular values of the best affine map ref -> pts (1 = similarity)."""
    M, *_ = np.linalg.lstsq(ref - ref.mean(0), pts - pts.mean(0), rcond=None)
    s = np.linalg.svd(M, compute_uv=False)
    return float(s[0] / s[1])


def loo_median_score(C):
    """Per row of a cosine matrix: median similarity to the other photos."""
    n = len(C)
    return np.array([np.median(np.delete(C[i], i)) for i in range(n)])


def aligned_crop(img, L5):
    import cv2
    return cv2.warpAffine(img, similarity_2d(L5, TEMPLATE), (112, 112), borderValue=0)


def ncc_crop(crop):
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)[16:96, 16:96]
    return (g - g.mean()) / (g.std() + 1e-6)


def embed(jobs, idx, L, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        if np.array_equal(z["j"], idx) and "G" in z.files:
            return z["E"], z["G"]
    import cv2
    import onnxruntime as ort
    sess = ort.InferenceSession(ARC, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    E = np.zeros((len(idx), 512), np.float32)
    G = np.zeros((len(idx), 80, 80), np.float32)
    for c, j in enumerate(idx):
        crop = aligned_crop(cv2.imread(jobs[j]["path"]), five_points(L[j]))
        x = (cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        e = sess.run(None, {name: x.transpose(2, 0, 1)[None]})[0][0]
        E[c], G[c] = e / np.linalg.norm(e), ncc_crop(crop)
        if (c + 1) % 250 == 0:
            print(json.dumps({"embedded": c + 1, "of": len(idx)}), flush=True)
    np.savez_compressed(cache, j=idx, E=E, G=G)
    return E, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    a = ap.parse_args()
    out = os.path.join(a.cpu, "labels")
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    mp = np.load(os.path.join(a.cpu, "mediapipe_PRIVATE.npz"))
    kate = json.load(open(os.path.join(a.cpu, "labels_kate_PRIVATE.json")))
    idx = np.array([j["j"] for j in jobs if j["group"] == "id"])
    who = np.array([jobs[j]["id"] for j in idx])
    tile = np.array([jobs[j]["rank"] + 1 for j in idx])
    L = mp["L"]
    E, G = embed(jobs, idx, L, os.path.join(out, "arcface_PRIVATE.npz"))

    marked = {(w, t): cat for cat in ("not_person", "unusable") for w, ts in kate[cat].items() for t in ts}
    kdup = [(w, tuple(sorted(p))) for w, ps in kate["duplicate_pairs"].items() for p in ps]

    score, stretch = np.zeros(len(idx)), np.ones(len(idx))
    dup_auto, dup_review = [], []
    for w in dict.fromkeys(who):
        m = np.where(who == w)[0]
        C = E[m] @ E[m].T
        score[m] = loo_median_score(C)
        for x, y in zip(*np.triu_indices(len(m), 1)):
            if C[x, y] > DUP_COS:
                ncc = float((G[m[x]] * G[m[y]]).mean())
                rec = (w, int(tile[m[x]]), int(tile[m[y]]), round(ncc, 3))
                if ncc >= NCC_AUTO:
                    dup_auto.append(rec)
                elif ncc >= NCC_REVIEW:
                    dup_review.append(rec)
        P = [L[idx[i], :, :2].astype(np.float64) for i in m]
        al = []
        for p in P:
            T = similarity_2d(p, P[0])
            al.append(p @ T[:, :2].T + T[:, 2])
        ref = np.median(al, axis=0)
        stretch[m] = [anisotropy(ref, p) for p in P]

    key = [(who[k], int(tile[k])) for k in range(len(idx))]
    excl = {}
    for k_, cat in marked.items():
        excl[k_] = f"kate:{cat}"
    for w, p in kdup:
        excl.setdefault((w, p[1]), "kate:duplicate")
    for w, t1, t2, ncc in dup_auto:
        excl.setdefault((w, max(t1, t2)), f"auto:duplicate of tile {min(t1, t2)} (ncc {ncc})")
    auto_id = [k for k in range(len(idx)) if score[k] < ID_AUTO]
    for k in auto_id:
        excl.setdefault(key[k], f"auto:identity (score {score[k]:.2f})")
    review_id = [k for k in range(len(idx)) if ID_AUTO <= score[k] < ID_REVIEW and key[k] not in excl]
    json.dump({"rule": "the PI's marks, plus ArcFace identity score below %.2f, plus later tile of a pair with "
                       "NCC at or above %.2f" % (ID_AUTO, NCC_AUTO),
               "exclude": [{"id": w, "tile": t, "j": int(idx[key.index((w, t))]), "reason": r}
                           for (w, t), r in sorted(excl.items())]},
              open(os.path.join(out, "exclusions_PRIVATE.json"), "w"), indent=1)

    is_np = np.array([marked.get(k_) == "not_person" for k_ in key])
    is_un = np.array([marked.get(k_) == "unusable" for k_ in key])
    clean = ~(is_np | is_un)
    per_id = {}
    for (w, t) in excl:
        per_id[w] = per_id.get(w, 0) + 1
    summ = {"thresholds": {"identity_auto_below": ID_AUTO, "identity_review_below": ID_REVIEW,
                           "duplicate_ncc_auto": NCC_AUTO, "duplicate_ncc_review": NCC_REVIEW},
            "photos": int(len(idx)),
            "validation_on_kate_marks": {
                "not_person_marked": int(is_np.sum()),
                "not_person_caught_auto": int((is_np & (score < ID_AUTO)).sum()),
                "not_person_missed": [f"{key[k][0]}:{key[k][1]} (score {score[k]:.2f})"
                                      for k in np.where(is_np & (score >= ID_AUTO))[0]],
                "auc_not_person_vs_unmarked": round(float(np.mean(score[is_np][:, None] < score[clean][None, :])), 4),
                "unmarked_score_p1_p5_p50": [round(float(x), 3) for x in np.percentile(score[clean], [1, 5, 50])],
                "duplicate_pairs_marked": len(kdup),
                "duplicate_pairs_caught": sum(any(w == d[0] and p == (d[1], d[2]) for d in dup_auto)
                                              for w, p in kdup),
                "unusable_marked": int(is_un.sum()),
                "unusable_caught": int((is_un & (score < ID_AUTO)).sum()),
                "stretch_check": "not used: the stretched photo the PI marked has anisotropy %.2f"
                                 % float(stretch[key.index(("I23", 7))])},
            "excluded_total": len(excl),
            "excluded_by_source": {"kate": sum(r.startswith("kate") for r in excl.values()),
                                   "auto_identity": sum(r.startswith("auto:identity") for r in excl.values()),
                                   "auto_duplicate": sum(r.startswith("auto:duplicate") for r in excl.values())},
            "auto_identity_not_marked_by_kate": [f"{key[k][0]}:{key[k][1]} (score {score[k]:.2f})"
                                                 for k in auto_id if key[k] not in marked],
            "auto_duplicates": [f"{w}:{t1}+{t2} (ncc {n_})" for w, t1, t2, n_ in dup_auto],
            "review_identity": [f"{key[k][0]}:{key[k][1]} (score {score[k]:.2f})" for k in review_id],
            "review_duplicates": [f"{w}:{t1}+{t2} (ncc {n_})" for w, t1, t2, n_ in dup_review],
            "excluded_per_identity_max": max(per_id.values()) if per_id else 0,
            "identities_over_10_excluded": [w for w, c in per_id.items() if c > 10]}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)

    # review sheet for the PI
    import cv2
    T = 170

    def tl(k, text, col=(0, 0, 0)):
        img = cv2.imread(jobs[idx[k]]["path"])
        s = T / max(img.shape[:2])
        im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        c = np.full((T + 22, T, 3), 255, np.uint8)
        c[22:22 + im.shape[0], :im.shape[1]] = im
        cv2.putText(c, text, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        return c

    def typical(w):
        m = np.where(who == w)[0]
        return [tl(t, f"typical, tile {tile[t]}") for t in m[np.argsort(-score[m])[:3]]]
    cells = []
    for k in [k for k in auto_id if key[k] not in marked]:
        cells.append(np.hstack([tl(k, f"{key[k][0]} tile {key[k][1]}: EXCLUDED {score[k]:.2f}", (0, 0, 255))]
                               + typical(key[k][0])))
    for k in review_id:
        cells.append(np.hstack([tl(k, f"{key[k][0]} tile {key[k][1]}: kept? {score[k]:.2f}", (200, 0, 0))]
                               + typical(key[k][0])))
    blank = np.full((T + 22, T, 3), 255, np.uint8)
    for w, t1, t2, n_ in dup_review:
        k1, k2 = key.index((w, t1)), key.index((w, t2))
        cells.append(np.hstack([tl(k1, f"{w} tile {t1}: same photo as", (0, 120, 0)),
                                tl(k2, f"tile {t2}? ncc {n_}", (0, 120, 0)), blank, blank]))
    if cells:
        while len(cells) % 3:
            cells.append(np.full_like(cells[0], 255))
        grid = np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)])
        head = np.full((34, grid.shape[1], 3), 255, np.uint8)
        cv2.putText(head, "Red: excluded automatically as another person. Blue: kept, borderline. Each next to 3 "
                    "typical photos. Green: kept pair, maybe the same photo.", (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(out, "review_PRIVATE.png"), np.vstack([head, grid]))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
