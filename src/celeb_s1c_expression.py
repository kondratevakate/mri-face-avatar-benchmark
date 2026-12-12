"""S1c look: how much of the 3DDFA within-person spread is expression and pose (exploratory, the PI 2026-11-13).

Same first N_IDS identities as S1b, now all 40 selected photos each (labels not yet checked by the PI). Three arms on
the same metrics:
- even10: 10 photos at evenly spaced age ranks (the S1b set);
- neutral10: per identity the 10 photos with the smallest expression score, the L2 norm of MediaPipe's
  blendshapes without "_neutral" (the protocol's expression measure; MediaPipe is independent of 3DDFA);
- adjusted: all 40 photos, signed residuals with the part explained by expression (and, in a second variant, also
  signed head pose) removed. The linear model is fitted on within-identity deviations of the OTHER identities
  (leave-one-identity-out) on the first K principal components of the blendshapes, then applied to the held-out
  identity, so no identity is cleaned with coefficients learned from itself.

Usage (system Python with torch + the 3DDFA_V2 checkout):
    python src/celeb_s1c_expression.py --p0 S0_DIR OUT_DIR [N_IDS]
Writes OUT_DIR/s1c_residuals_PRIVATE.npz (cache), s1c_metrics.json (aggregates) and s1c_facefree.png.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from celeb_s1_metrics import umeyama, apply, kp_vertices  # noqa: E402
from celeb_s1b_time import vertex_normals, face_map, IMDB, PER_ID, SEED, MAP_MM  # noqa: E402

K_BS = 10


def run_3ddfa(ids, out):
    cache = os.path.join(out, "s1c_residuals_PRIVATE.npz")
    if os.path.exists(cache):
        return dict(np.load(cache))  # own file, plain numeric and unicode arrays: no pickle
    import cv2
    import run_tddfa
    fb, tddfa = run_tddfa.load("mb1_120x120.yml")
    u = np.asarray(tddfa.bfm.u, np.float64).reshape(-1, 3)
    k68 = kp_vertices(np.asarray(tddfa.bfm.keypoints), len(u))
    n = vertex_normals(u, np.asarray(tddfa.tri))
    if n[k68[30], 2] < 0:
        n = -n
    D, age, who, photo, rank = [], [], [], [], []
    for ident in ids:
        for k, (p, ag) in enumerate(zip(ident["photos"], ident["ages"])):
            img = cv2.imread(os.path.join(IMDB, p))
            boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1] if img is not None else []
            if not boxes:
                continue
            params, rois = tddfa(img, boxes)
            par = params[0].copy()
            pid0 = par.copy()
            pid0[12:52] = 0.0
            V, Vm = (tddfa.recon_vers([q], rois, dense_flag=True)[0].T.astype(np.float64) for q in (par, pid0))
            Va = apply(umeyama(V, Vm), V)
            s, Rm, _ = umeyama(Vm, u)
            D.append(((s * (Va - Vm) @ Rm.T / 1000.0) * n).sum(1).astype(np.float32))
            age.append(ag), who.append(ident["index"]), photo.append(p), rank.append(k)
        print(json.dumps({"id": ident["index"], "n": int(sum(w == ident["index"] for w in who))}), flush=True)
    res = dict(D=np.stack(D), age=np.array(age, float), who=np.array(who), photo=np.array(photo),
               rank=np.array(rank), u=u.astype(np.float32))
    np.savez_compressed(cache, **res)
    return res


def metrics(D, who, age):
    """Pair distance = mean |d_i - d_j| over vertices (signed residual along the template normal, mm)."""
    N = len(D)
    dist = np.zeros((N, N))
    for i in range(N):
        dist[i] = np.abs(D - D[i]).mean(1)
    same = who[:, None] == who[None, :]
    iu = np.triu_indices(N, 1)
    w_d, b_d = dist[iu][same[iu]], dist[iu][~same[iu]]
    gap = np.abs(age[:, None] - age[None, :])[iu][same[iu]]
    dn = dist + np.diag(np.full(N, np.inf))
    rank1 = float(np.mean(who[dn.argmin(1)] == who))
    chance = float(np.mean([(np.sum(who == w) - 1) / (N - 1) for w in who]))
    rng = np.random.default_rng(SEED)
    bs = rng.choice(b_d, min(len(b_d), 20000), replace=False)
    auc = float(np.mean(w_d[:, None] < bs[None, :]))
    Dc = D - D.mean(0)
    G = np.stack([D[who == w].mean(0) for w in who])
    share = float(((G - D.mean(0)) ** 2).sum() / (Dc ** 2).sum())
    nul = (len(set(who)) - 1) / (N - 1)
    by_gap = {f"{lo}-{hi}y": round(float(np.median(w_d[(gap >= lo) & (gap < hi)])), 3)
              for lo, hi in [(0, 2), (2, 6), (6, 12), (12, 60)] if np.any((gap >= lo) & (gap < hi))}
    return {"n": N, "within_mm": round(float(np.median(w_d)), 3), "between_mm": round(float(np.median(b_d)), 3),
            "ratio": round(float(np.median(b_d) / np.median(w_d)), 3), "rank1": round(rank1, 3),
            "rank1_chance": round(chance, 3), "auc": round(auc, 3),
            "between_person_share": round(share, 3), "share_if_no_identity": round(nul, 3),
            "within_by_age_gap_mm": by_gap}


def loio_adjust(D, X, who):
    """Remove the part of D linear in X, coefficients from within-identity deviations of the other identities."""
    out = np.empty_like(D)
    for w in np.unique(who):
        tr, te = who != w, who == w
        Xt, Dt = X[tr].copy(), D[tr].copy()
        for v in np.unique(who[tr]):
            m = who[tr] == v
            Xt[m] -= Xt[m].mean(0)
            Dt[m] -= Dt[m].mean(0)
        beta, *_ = np.linalg.lstsq(Xt, Dt, rcond=None)
        out[te] = D[te] - (X[te] - X[tr].mean(0)) @ beta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("s0")
    ap.add_argument("out")
    ap.add_argument("n_ids", nargs="?", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(os.path.join(a.s0, "s0_selection_PRIVATE.json")))
    ids = [i for i in sel["identities"] if i["primary"]][:a.n_ids]
    r = run_3ddfa(ids, a.out)
    D, who, age, rank, u = r["D"].astype(float), r["who"], r["age"], r["rank"], r["u"].astype(float)

    mp = np.load(os.path.join(a.s0, "s0_mediapipe_PRIVATE.npz"))
    pos = {p: i for i, p in enumerate(mp["path"])}
    ix = np.array([pos[p] for p in r["photo"]])
    B = mp["blendshapes"][ix][:, 1:].astype(float)  # drop "_neutral"
    pose = mp["pose"][ix].astype(float)
    expr = np.linalg.norm(B, axis=1)

    even = np.zeros(len(D), bool)
    neutral = np.zeros(len(D), bool)
    for w in np.unique(who):
        m = np.where(who == w)[0]
        ks = set(np.round(np.linspace(0, 39, PER_ID)).astype(int))
        even[m[[rank[i] in ks for i in m]]] = True
        neutral[m[np.argsort(expr[m])[:PER_ID]]] = True

    Bc = B - B.mean(0)
    _, _, Vt = np.linalg.svd(Bc, full_matrices=False)
    Xe = Bc @ Vt[:K_BS].T
    Xep = np.c_[Xe, pose]
    D_e = loio_adjust(D, Xe, who)
    D_ep = loio_adjust(D, Xep, who)

    def slope_null(Dx):
        def pooled(ag):
            num, den = np.zeros(Dx.shape[1]), 0.0
            for w in np.unique(who):
                m = who == w
                x = ag[m] - ag[m].mean()
                num += x @ (Dx[m] - Dx[m].mean(0))
                den += x @ x
            return 10 * num / den
        s = pooled(age)
        rng = np.random.default_rng(SEED)
        mx = []
        for _ in range(200):
            ag = age.copy()
            for w in np.unique(who):
                m = np.where(who == w)[0]
                ag[m] = rng.permutation(ag[m])
            mx.append(np.abs(pooled(ag)).max())
        return s, {"abs_median_mm_per_decade": round(float(np.median(np.abs(s))), 3),
                   "vertices_above_maxstat_perm95": int(np.sum(np.abs(s) > np.percentile(mx, 95)))}

    s_raw, age_raw = slope_null(D)
    s_ep, age_ep = slope_null(D_ep)
    res = {"preprocessing": "P0", "status": "exploratory S1c, labels not yet checked", "method": "3DDFA-V2 mb1",
           "distance": "mean |signed residual difference| along template normals (mm)",
           "expression_score_median": {"even10": round(float(np.median(expr[even])), 3),
                                       "neutral10": round(float(np.median(expr[neutral])), 3),
                                       "all40": round(float(np.median(expr)), 3)},
           "arms": {"even10": metrics(D[even], who[even], age[even]),
                    "neutral10": metrics(D[neutral], who[neutral], age[neutral]),
                    "all40_raw": metrics(D, who, age),
                    "all40_minus_expression": metrics(D_e, who, age),
                    "all40_minus_expression_pose": metrics(D_ep, who, age)},
           "age_slope_all40_raw": age_raw, "age_slope_all40_minus_expression_pose": age_ep,
           "k_blendshape_pcs": K_BS, "seed": SEED}
    json.dump(res, open(os.path.join(a.out, "s1c_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(u[:, 2])
    uid = list(dict.fromkeys(who))

    def strip(Dx, mask):
        rows = []
        for w in uid:
            m = np.where((who == w) & mask)[0]
            m = m[np.argsort(age[m])][:PER_ID]
            rows.append(np.hstack([face_map(u, Dx[k], MAP_MM, 120, order) for k in m]
                                  + [np.full((120, 120, 3), 255, np.uint8)] * (PER_ID - len(m))))
        return cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(1, 3, figsize=(24, 11))
    yt = ([60 + 120 * i for i in range(len(uid))], uid)
    for k_, (img, t) in enumerate([(strip(D, even), "even 10 by age, raw"),
                                   (strip(D, neutral), "10 most neutral, raw"),
                                   (strip(D_ep, even), "expression + pose removed (even 10 shown; numbers: all 40)")]):
        ax[k_].imshow(img)
        ax[k_].set_yticks(*yt)
        ax[k_].set_xticks([])
        arm = {0: "even10", 1: "neutral10", 2: "all40_minus_expression_pose"}[k_]
        m_ = res["arms"][arm]
        ax[k_].set_title(f"{t}\nwithin {m_['within_mm']} mm, between {m_['between_mm']} mm, ratio {m_['ratio']}, "
                         f"rank-1 {m_['rank1']} (chance {m_['rank1_chance']})", fontsize=10)
    fig.suptitle(f"3DDFA signed identity residual (red outward, blue inward, +-{MAP_MM:g} mm) on the mean shape; "
                 "each row one person, left to right by age", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "s1c_facefree.png"), dpi=90)


if __name__ == "__main__":
    main()
