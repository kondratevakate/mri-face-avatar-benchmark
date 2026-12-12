"""S0 of the celebrity photo arm (docs/PROTOCOL_photo_identity_spread.md, preprocessing P0): photo eligibility and
identity selection on IMDB-WIKI. No reconstruction happens here.

Usage (Python env with mediapipe==1.2.2):
    python -I src/celeb_s0_select.py --p0 OUT_DIR
OUT_DIR must be the private folder (data/projects/mri-face-avatar-benchmark/celeb-photo-arm/...). Everything written
there may contain celeb_ids and file names; only `summary_public.json` is safe for git.

`--p0` is required on purpose: the preprocessing version is never a silent default.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from datetime import date

import numpy as np
import scipy.io as sio

DATA = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")
IMDB = os.path.join(DATA, r"datasets\biometrics\imdb-wiki\version-unverified\raw\imdb_crop")
KIN = os.path.join(DATA, r"projects\identity-ladder-metric\imdb-wiki-kinship-2026-11-04")
MODEL = os.path.join(DATA, r"projects\identity-ladder-metric\models\mediapipe-face-landmarker-v2\face_landmarker.task")

# P0 rules (protocol section "Photo eligibility (P0)" and "Identity selection").
P0 = dict(face_score_min=3.0, age_min=5, age_max=95, yaw_max=20.0, pitch_max=15.0, face_h_min=100.0,
          min_photos=40, min_span=20, n_ids=20, per_id=40, max_sib_pairs=60, stranger_age_tol=5, seed=20261112)
FOREHEAD, CHIN = 10, 152  # MediaPipe face mesh landmark indices


def matlab_year(dn):
    """MATLAB datenum -> calendar year (datenum 1 = 0000-01-01; Python ordinal 1 = 0001-01-01)."""
    return date.fromordinal(int(dn) - 366).year if dn > 366 else -1


def pose_from_matrix(T):
    R = np.asarray(T)[:3, :3]
    yaw = math.degrees(math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])))
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def load_meta():
    m = sio.loadmat(os.path.join(IMDB, "imdb.mat"))["imdb"][0, 0]
    path = np.array([p[0] for p in m["full_path"][0]])
    nm = np.array([re.search(r"(nm\d+)", p).group(1) for p in path])
    by = np.array([matlab_year(d) for d in m["dob"][0]])
    taken = m["photo_taken"][0].astype(int)
    age = taken - by
    fs, sfs = m["face_score"][0], m["second_face_score"][0]
    gender = m["gender"][0]
    meta_ok = (np.isfinite(fs) & (fs > P0["face_score_min"]) & ~np.isfinite(sfs) & (by > 1800)
               & (age >= P0["age_min"]) & (age <= P0["age_max"]))
    return dict(path=path, nm=nm, cid=m["celeb_id"][0].astype(int), age=age, gender=gender, meta_ok=meta_ok)


def run_mediapipe(paths, log_every=500):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=2,
        output_facial_transformation_matrixes=True, output_face_blendshapes=True))
    n = len(paths)
    nf = np.zeros(n, np.int8)
    pose = np.full((n, 3), np.nan, np.float32)
    fh = np.full(n, np.nan, np.float32)
    bs = np.full((n, 52), np.nan, np.float32)
    status = np.empty(n, dtype=object)
    t0 = time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(os.path.join(IMDB, p))
        if img is None:
            status[i] = "unreadable"
            continue
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        nf[i] = len(r.face_landmarks)
        if nf[i] == 0:
            status[i] = "no_face"
            continue
        status[i] = "ok"
        L = r.face_landmarks[0]
        fh[i] = math.hypot((L[FOREHEAD].x - L[CHIN].x) * img.shape[1], (L[FOREHEAD].y - L[CHIN].y) * img.shape[0])
        pose[i] = pose_from_matrix(r.facial_transformation_matrixes[0])
        bs[i] = [c.score for c in r.face_blendshapes[0]]
        if (i + 1) % log_every == 0 or i + 1 == n:
            el = time.time() - t0
            print(json.dumps({"done": i + 1, "of": n, "s_per_img": round(el / (i + 1), 4),
                              "eta_min": round(el / (i + 1) * (n - i - 1) / 60, 1)}), flush=True)
    return nf, pose, fh, bs, status


def eligible(nf, pose, fh):
    return ((nf == 1) & (np.abs(pose[:, 0]) <= P0["yaw_max"]) & (np.abs(pose[:, 1]) <= P0["pitch_max"])
            & (fh >= P0["face_h_min"]))


def sibling_pairs():
    d = json.load(open(os.path.join(KIN, "pairs.json"), encoding="utf-8"))["pairs"]
    labels = json.load(open(os.path.join(KIN, "qualifier_labels.json"), encoding="utf-8"))
    lab = {k: json.dumps(v).lower() for k, v in labels.items()}
    sib, twin = [], []
    for q in d:
        if q["relation"] != "sibling":
            continue
        ql = " ".join(lab.get(k, "") for k in q["kinship_qualifiers"])
        if "half" in ql or "step" in ql:
            continue
        (twin if ("twin" in ql or q["same_dob"]) else sib).append((q["a"], q["b"]))
    return sib, twin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = load_meta()
    ok = M["meta_ok"]

    # Candidates by metadata, then MediaPipe on every metadata-eligible photo of candidates and kin.
    cand = []
    for c in np.unique(M["cid"][ok]):
        ag = M["age"][ok & (M["cid"] == c)]
        if len(ag) >= P0["min_photos"] and np.ptp(ag) >= P0["min_span"]:
            cand.append(c)
    sib, twin = sibling_pairs()
    kin_nm = {x for pr in sib + twin for x in pr}
    todo = np.where(ok & (np.isin(M["cid"], cand) | np.isin(M["nm"], list(kin_nm))))[0]
    print(json.dumps({"candidates_meta": len(cand), "photos_to_detect": int(len(todo))}), flush=True)
    nf, pose, fh, bs, status = run_mediapipe(M["path"][todo])
    el = eligible(nf, pose, fh)
    np.savez_compressed(os.path.join(a.out, "s0_mediapipe_PRIVATE.npz"), idx=todo, path=M["path"][todo],
                        cid=M["cid"][todo], nm=M["nm"][todo], age=M["age"][todo], n_faces=nf, pose=pose,
                        face_h=fh, blendshapes=bs, status=status.astype(str), eligible=el, p0=json.dumps(P0))

    # Identity ranking on fully eligible photos.
    rank = []
    for c in cand:
        s = (M["cid"][todo] == c) & el
        ag = M["age"][todo][s]
        if len(ag) >= P0["min_photos"] and np.ptp(ag) >= P0["min_span"]:
            rank.append((-int(s.sum()), int(c)))
    rank.sort()
    ids = []
    for k, (neg, c) in enumerate(rank):
        s = np.where((M["cid"][todo] == c) & el)[0]
        s = s[np.argsort(M["age"][todo][s], kind="stable")]
        pick = s[np.round(np.linspace(0, len(s) - 1, P0["per_id"])).astype(int)]
        ids.append({"index": f"I{k + 1:02d}", "celeb_id": c, "n_eligible": -neg, "primary": k < P0["n_ids"],
                    "photos": [str(p) for p in M["path"][todo][pick]],
                    "ages": [int(x) for x in M["age"][todo][pick]]})

    # Siblings and twins: one eligible photo per person, smallest |yaw| + |pitch|.
    def best(nmid):
        s = np.where((M["nm"][todo] == nmid) & el)[0]
        if not len(s):
            return None
        j = s[np.argmin(np.abs(pose[s, 0]) + np.abs(pose[s, 1]))]
        return {"photo": str(M["path"][todo][j]), "age": int(M["age"][todo][j]),
                "gender": float(M["gender"][todo[j]])}
    kin = {"sibling": [], "twin": []}
    for rel, prs in (("sibling", sib), ("twin", twin)):
        for x, y in prs:
            bx, by_ = best(x), best(y)
            if bx and by_:
                kin[rel].append({"a": x, "b": y, "pa": bx, "pb": by_})
    kin["sibling"] = kin["sibling"][:P0["max_sib_pairs"]]

    # Matched strangers: same sexes, ages within tolerance, no shared person with any kin pair.
    rng = np.random.default_rng(P0["seed"])
    pool_idx = np.where(el & ~np.isin(M["nm"][todo], list(kin_nm)))[0]
    pool_nm = M["nm"][todo][pool_idx]
    strangers = []
    for pr in kin["sibling"]:
        used, pair = set(), []
        for side in ("pa", "pb"):
            g, ag = pr[side]["gender"], pr[side]["age"]
            cands = pool_idx[(M["gender"][todo[pool_idx]] == g)
                             & (np.abs(M["age"][todo][pool_idx] - ag) <= P0["stranger_age_tol"])
                             & ~np.isin(pool_nm, list(used))]
            if not len(cands):
                break
            j = rng.choice(cands)
            used.add(M["nm"][todo][j])
            pair.append({"photo": str(M["path"][todo][j]), "age": int(M["age"][todo][j])})
        if len(pair) == 2:
            strangers.append(pair)

    json.dump({"p0": P0, "identities": ids, "kin": kin, "strangers": strangers},
              open(os.path.join(a.out, "s0_selection_PRIVATE.json"), "w"), indent=1)
    prim = [i for i in ids if i["primary"]]
    pub = {"protocol": "docs/PROTOCOL_photo_identity_spread.md", "preprocessing": "P0", "p0": P0,
           "photos_detected": int(len(todo)), "status_counts": {s: int((status == s).sum()) for s in set(status)},
           "eligible_photos": int(el.sum()), "identities_meeting_rule": len(rank),
           "primary_n_eligible_min_max": [min(i["n_eligible"] for i in prim), max(i["n_eligible"] for i in prim)]
           if prim else None,
           "primary_age_span_median": float(np.median([max(i["ages"]) - min(i["ages"]) for i in prim])) if prim
           else None,
           "sibling_pairs": len(kin["sibling"]), "twin_pairs": len(kin["twin"]), "stranger_pairs": len(strangers)}
    json.dump(pub, open(os.path.join(a.out, "summary_public.json"), "w"), indent=1)
    print(json.dumps(pub), flush=True)


if __name__ == "__main__":
    sys.exit(main())
