"""S1b look: several identities over time with 3DDFA-V2 (CPU), before the label check and the GPU runs.

Exploratory smoke extension of S1 (docs/PROTOCOL_photo_identity_spread.md, P0) asked for by the PI on 2026-11-13: the
first N_IDS identities, 10 photos each at evenly spaced age ranks of their 40 selected photos. Not part of the
pre-stated analysis (labels not yet checked by the PI); numbers are descriptive only.

Usage (system Python with torch + the 3DDFA_V2 checkout, see src/run_tddfa.py):
    python src/celeb_s1b_time.py --p0 S0_DIR OUT_DIR [N_IDS]

Writes to OUT_DIR (private folder):
- time_PRIVATE.png: per identity, the photos by age with the 3DDFA mesh, and under each photo the signed identity
  residual (along the template normal) drawn on the BFM mean shape (the PI only: contains photos);
- time_facefree.png: residual maps over age, distance-to-template and pair distances versus age gap, and the
  pooled within-person age slope per vertex with a within-identity age-permutation null (no photo pixels);
- s1b_metrics.json: aggregates only.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_tddfa  # noqa: E402
from celeb_s1_metrics import umeyama, apply, kp_vertices, draw, tile, K68_EYES  # noqa: E402

IMDB = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "biometrics", "imdb-wiki", "version-unverified", "raw", "imdb_crop")
PER_ID = 10
N_PERM = 200
SEED = 20261112
MAP_MM = 2.0  # colour range of the signed residual maps, +-mm


def vertex_normals(u, tri):
    tri = tri if tri.shape[1] == 3 else tri.T
    fn = np.cross(u[tri[:, 1]] - u[tri[:, 0]], u[tri[:, 2]] - u[tri[:, 0]])
    n = np.zeros_like(u)
    for c in range(3):
        np.add.at(n, tri[:, c], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def diverging(x, lim):
    """Blue (inward, negative) - white - red (outward, positive), BGR uint8."""
    t = np.clip(x / lim, -1, 1)[:, None]
    white, red, blue = np.array([255, 255, 255.]), np.array([40, 40, 200.]), np.array([200, 90, 30.])
    return np.where(t >= 0, white + t * (red - white), white - t * (blue - white)).astype(np.uint8)


def face_map(u, val, lim, size=200, order=None):
    import cv2
    xy = u[:, :2]
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)).max() * (size - 10) + 5
    canvas = np.full((size, size, 3), 255, np.uint8)
    col = diverging(val, lim)
    for v in (order if order is not None else np.argsort(u[:, 2]))[::2]:
        cv2.circle(canvas, (int(xy[v, 0]), int(size - xy[v, 1])), 1, tuple(int(c) for c in col[v]), -1)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("s0")
    ap.add_argument("out")
    ap.add_argument("n_ids", nargs="?", type=int, default=8)
    a = ap.parse_args()
    import cv2
    os.makedirs(a.out, exist_ok=True)
    sel = json.load(open(os.path.join(a.s0, "s0_selection_PRIVATE.json")))
    ids = [i for i in sel["identities"] if i["primary"]][:a.n_ids]

    fb, tddfa = run_tddfa.load("mb1_120x120.yml")
    u = np.asarray(tddfa.bfm.u, np.float64).reshape(-1, 3)
    tri = np.asarray(tddfa.tri)
    k68 = kp_vertices(np.asarray(tddfa.bfm.keypoints), len(u))
    n = vertex_normals(u, tri)
    if n[k68[30], 2] < 0:  # nose tip normal must point to the front (+z)
        n = -n
    iod_mm = np.linalg.norm(u[k68[K68_EYES[0]]] - u[k68[K68_EYES[1]]]) / 1000.0
    order = np.argsort(u[:, 2])

    recs, sheet_rows, t0 = [], [], time.time()
    for ident in ids:
        ks = np.round(np.linspace(0, len(ident["photos"]) - 1, PER_ID)).astype(int)
        top, bottom = [], []
        for k in ks:
            p, age = ident["photos"][k], ident["ages"][k]
            img = cv2.imread(os.path.join(IMDB, p))
            boxes = sorted(fb(img), key=lambda b: b[4], reverse=True)[:1] if img is not None else []
            if not boxes:
                top.append(tile(np.full((200, 200, 3), 200, np.uint8), 200))
                bottom.append(np.full((200, 200, 3), 230, np.uint8))
                continue
            params, rois = tddfa(img, boxes)
            par = params[0].copy()
            pid0 = par.copy()
            pid0[12:52] = 0.0
            V, Vm = (tddfa.recon_vers([q], rois, dense_flag=True)[0].T.astype(np.float64) for q in (par, pid0))
            Va = apply(umeyama(V, Vm), V)
            s, Rm, _ = umeyama(Vm, u)
            R = s * (Va - Vm) @ Rm.T / 1000.0
            d = (R * n).sum(1)
            recs.append(dict(id=ident["index"], age=age, photo=p, R=R.astype(np.float32), d=d.astype(np.float32)))
            t = tile(draw(img, V, (0, 160, 0), every=60), 200)
            cv2.putText(t, f"age {age}", (4, 194), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            top.append(t)
            bottom.append(face_map(u, d, MAP_MM, 200, order))
        lab = np.full((400, 60, 3), 255, np.uint8)
        cv2.putText(lab, ident["index"], (4, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        sheet_rows.append(np.hstack([lab, np.vstack([np.hstack(top), np.hstack(bottom)])]))
        print(json.dumps({"id": ident["index"], "photos_ok": sum(r["id"] == ident["index"] for r in recs),
                          "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    cv2.imwrite(os.path.join(a.out, "time_PRIVATE.png"), np.vstack(sheet_rows))

    # ---- metrics (aggregates only)
    N = len(recs)
    R = np.stack([r["R"] for r in recs]).astype(np.float64)
    D = np.stack([r["d"] for r in recs]).astype(np.float64)
    age = np.array([r["age"] for r in recs], float)
    who = np.array([r["id"] for r in recs])
    np.savez_compressed(os.path.join(a.out, "s1b_residuals_PRIVATE.npz"), D=D.astype(np.float32), age=age, who=who,
                        photo=np.array([r["photo"] for r in recs]), u=u.astype(np.float32))
    a_mm = np.linalg.norm(R, axis=2).mean(1)
    dist = np.zeros((N, N))
    for i, j in itertools.combinations(range(N), 2):
        dist[i, j] = dist[j, i] = np.linalg.norm(R[i] - R[j], axis=1).mean()
    same = who[:, None] == who[None, :]
    iu = np.triu_indices(N, 1)
    w_d, w_gap = dist[iu][same[iu]], np.abs(age[:, None] - age[None, :])[iu][same[iu]]
    b_d = dist[iu][~same[iu]]
    d_nn = dist + np.diag(np.full(N, np.inf))
    rank1 = float(np.mean(who[d_nn.argmin(1)] == who))
    chance = float(np.mean([(np.sum(who == w) - 1) / (N - 1) for w in who]))
    # verification AUC: P(within < between)
    auc = float(np.mean(w_d[:, None] < b_d[None, :]) + 0.5 * np.mean(w_d[:, None] == b_d[None, :]))

    def pooled_slope(dv, ag):
        num = np.zeros(dv.shape[1])
        den = 0.0
        for w in np.unique(who):
            m = who == w
            x = ag[m] - ag[m].mean()
            num += x @ (dv[m] - dv[m].mean(0))
            den += x @ x
        return 10.0 * num / den  # mm per decade

    slope = pooled_slope(D, age)
    rng = np.random.default_rng(SEED)
    null_max = []
    null_abs = []
    for _ in range(N_PERM):
        ag = age.copy()
        for w in np.unique(who):
            m = np.where(who == w)[0]
            ag[m] = rng.permutation(ag[m])
        s_ = pooled_slope(D, ag)
        null_abs.append(np.abs(s_))
        null_max.append(np.abs(s_).max())
    null_abs = np.array(null_abs)
    thr_vertex = np.percentile(null_abs, 95, axis=0)
    thr_max = float(np.percentile(null_max, 95))
    frac_vertex = float(np.mean(np.abs(slope) > thr_vertex))
    n_fwer = int(np.sum(np.abs(slope) > thr_max))

    def q(x):
        x = np.asarray(x, float)
        return {"n": int(len(x)), "median": round(float(np.median(x)), 3),
                "iqr": [round(float(np.percentile(x, 25)), 3), round(float(np.percentile(x, 75)), 3)]}

    gap_bins = [(0, 2), (2, 6), (6, 12), (12, 60)]
    res = {"preprocessing": "P0", "status": "exploratory S1b, labels not yet checked", "method": "3DDFA-V2 mb1",
           "n_identities": len(ids), "n_photos_ok": N, "bfm_iod_mm": round(iod_mm, 2),
           "a_to_template_mm": q(a_mm), "within_person_pair_mm": q(w_d), "between_person_pair_mm": q(b_d),
           "within_by_age_gap_mm": {f"{lo}-{hi}y": q(w_d[(w_gap >= lo) & (w_gap < hi)])
                                    for lo, hi in gap_bins if np.any((w_gap >= lo) & (w_gap < hi))},
           "ratio_between_over_within_median": round(float(np.median(b_d) / np.median(w_d)), 3),
           "rank1_loo": round(rank1, 3), "rank1_chance": round(chance, 3), "verification_auc": round(auc, 3),
           "age_slope_mm_per_decade_abs_median": round(float(np.median(np.abs(slope))), 3),
           "age_slope_frac_vertices_above_perm95": round(frac_vertex, 3),
           "age_slope_vertices_above_maxstat_perm95": n_fwer, "n_perm": N_PERM, "seed": SEED}
    json.dump(res, open(os.path.join(a.out, "s1b_metrics.json"), "w"), indent=1)

    # ---- face-free figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    uid = list(dict.fromkeys(who))
    fig = plt.figure(figsize=(16, 4 + 1.6 * len(uid)))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6 * len(uid), 4])
    ax0 = fig.add_subplot(gs[0, :])
    strip = []
    for w in uid:
        m = np.where(who == w)[0]
        strip.append(np.hstack([face_map(u, D[k], MAP_MM, 160, order) for k in m]
                               + [np.full((160, 160, 3), 255, np.uint8)] * (PER_ID - len(m))))
    ax0.imshow(cv2.cvtColor(np.vstack(strip), cv2.COLOR_BGR2RGB))
    ax0.set_yticks([80 + 160 * i for i in range(len(uid))], [f"{w}\n{int(age[who == w].min())}-"
                                                             f"{int(age[who == w].max())} y" for w in uid])
    ax0.set_xticks([])
    ax0.set_title(f"Identity residual of 3DDFA along the template normal, each person left to right by age "
                  f"(red = outward, blue = inward, +-{MAP_MM:g} mm), drawn on the model's mean shape")
    ax1 = fig.add_subplot(gs[1, 0])
    for w in uid:
        m = who == w
        o = np.argsort(age[m])
        ax1.plot(age[m][o], a_mm[m][o], "o-", ms=3, lw=1, label=w)
    ax1.set_xlabel("age (years)")
    ax1.set_ylabel("distance to own template (mm)")
    ax1.legend(fontsize=7, ncol=2)
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.scatter(w_gap, w_d, s=6, alpha=0.5, label="same person")
    lo_, md_, hi_ = np.percentile(b_d, [25, 50, 75])
    ax2.axhspan(lo_, hi_, color="grey", alpha=0.25, label="different people (IQR)")
    ax2.axhline(md_, color="grey")
    ax2.set_xlabel("age gap between the two photos (years)")
    ax2.set_ylabel("pair distance of residuals (mm)")
    ax2.set_title(f"rank-1 {rank1:.2f} (chance {chance:.2f}), AUC {auc:.2f}", fontsize=9)
    ax2.legend(fontsize=7)
    ax3 = fig.add_subplot(gs[1, 2])
    sl = face_map(u, slope, max(0.5, float(np.percentile(np.abs(slope), 99))), 300, order)
    ax3.imshow(cv2.cvtColor(sl, cv2.COLOR_BGR2RGB))
    ax3.axis("off")
    ax3.set_title(f"within-person age slope (mm/decade, +-{max(0.5, float(np.percentile(np.abs(slope), 99))):.2f})\n"
                  f"{100 * frac_vertex:.0f}% of vertices above the per-vertex permutation 95% "
                  f"(5% expected by chance)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "time_facefree.png"), dpi=110)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
