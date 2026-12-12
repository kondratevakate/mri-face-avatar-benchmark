"""Tests 1, 2, 5, the nuisance model and E3 of the celebrity photo arm, for the CPU methods.

Protocol: docs/PROTOCOL_photo_identity_spread.md (P0, A1, A2). Methods here: 3DDFA-V2 (identity residuals) and
the MediaPipe 2D-landmark baseline (2D Procrustes, IOD units, no template). The same functions take any method
that provides a photo-by-photo distance matrix, so the GPU methods plug in later.

Per amendment A3 (the PI, 2026-11-13):
- nuisance and ageing models are fitted per identity (OLS) and the coefficients averaged, with a bootstrap over
  identities, instead of one mixed model: pairs within an identity are not independent given a random intercept;
- 3DDFA pair distances use every 4th vertex of the dense mesh;
- the MediaPipe baseline has no mirror perturbation in L0 (no left-right landmark map);
- L1 and L2 are pose-matched to the kin and stranger photos (unmatched values kept as secondary).
Still open:
- A2 occluder covariates are not in yet (flags pending the PI's verdict);
- labels are unchecked until the PI returns the S0 sheets: the status field says so.

Usage (system Python): python src/celeb_analysis.py --p0 CPU_DIR [--labels-checked]
Writes CPU_DIR/analysis/metrics.json (aggregates only) and ladder_facefree.png.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ageing_delta import region_masks  # noqa: E402

SEED, N_BOOT, STEP = 20261112, 2000, 4
MRI = os.path.join(os.path.dirname(__file__), "..", "artifacts", "night-20261108", "analysis-v6",
                   "paper_analysis.json")
K68 = dict(eye_r=range(36, 42), eye_l=range(42, 48), mouth=range(48, 68))


def boot_ci(x, rng, stat=np.mean):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return [round(float(stat(x)), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4),
            int(len(x))]


def bfm_head_frame(u_mm, k68):
    """MRI-arm head frame on the BFM mean shape (mrirender.head_frame rule): origin midway between the eye centre
    and the mouth centre, x toward the subject's left, y up, z out of the face."""
    er, el, mo = (u_mm[k68[list(K68[k])]].mean(0) for k in ("eye_r", "eye_l", "mouth"))
    eye_mid = 0.5 * (er + el)
    x = (el - er) / np.linalg.norm(el - er)
    y = eye_mid - mo
    y = y - (y @ x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return (u_mm - 0.5 * (eye_mid + mo)) @ np.stack([x, y, z]).T


def load_tddfa(cpu):
    bfm = np.load(os.path.join(cpu, "tddfa", "bfm.npz"))
    u = bfm["u"].astype(np.float64) / 1000.0  # mm
    sub = np.arange(0, len(u), STEP)
    js, st, R = [], [], []
    for f in sorted(glob.glob(os.path.join(cpu, "tddfa", "chunk_*.npz"))):
        z = np.load(f)
        js.append(z["j"]), st.append(z["status"]), R.append(z["R"][:, sub].astype(np.float32))
    js, st, R = np.concatenate(js), np.concatenate(st), np.concatenate(R)
    o = np.argsort(js)
    k68 = bfm["k68"]
    iod = float(np.linalg.norm(u[k68[36]] - u[k68[45]]))
    # mirror map: vertex nearest to the reflected position on the mean shape
    from scipy.spatial import cKDTree
    us = u[sub]
    _, mir = cKDTree(us).query(us * np.array([-1.0, 1.0, 1.0]))
    return dict(R=R[o], ok=(st[o] == "ok"), u=us, n=bfm["normals"][sub].astype(np.float64), mir=mir, iod=iod,
                head=bfm_head_frame(u, k68)[sub])


def dist_rows(R, rows, cols):
    """Mean per-vertex norm of (r_i - r_j) for i in rows, j in cols."""
    out = np.empty((len(rows), len(cols)), np.float32)
    Rc = R[cols]
    for a_, i in enumerate(rows):
        out[a_] = np.linalg.norm(Rc - R[i], axis=2).mean(1)
    return out


def procrustes2d_matrix(L, idx):
    """2D similarity-aligned mean landmark distance in IOD units (outer eye corners 33, 263) between photos."""
    X = L[idx][:, :, :2].astype(np.float64)
    X = X - X.mean(1, keepdims=True)
    iod = np.linalg.norm(X[:, 33] - X[:, 263], axis=1)
    X = X / iod[:, None, None]
    Zc = X[..., 0] + 1j * X[..., 1]  # complex form: optimal 2D similarity is a complex scalar
    nrm = (np.abs(Zc) ** 2).sum(1)
    out = np.empty((len(idx), len(idx)), np.float32)
    for i in range(len(idx)):
        c = (Zc * np.conj(Zc[i])[None, :]).sum(1) / nrm[i]  # maps photo i onto every photo j
        out[i] = np.abs(Zc - c[:, None] * Zc[i][None, :]).mean(1)
    return 0.5 * (out + out.T)


def per_identity_ols(y_fn, ids):
    """y_fn(identity) -> (y, X with intercept first). Returns coefficient rows per identity."""
    rows = []
    for w in ids:
        y, X = y_fn(w)
        good = np.isfinite(y) & np.isfinite(X).all(1)
        if good.sum() < X.shape[1] + 3:
            rows.append(np.full(X.shape[1], np.nan))
            continue
        rows.append(np.linalg.lstsq(X[good], y[good], rcond=None)[0])
    return np.array(rows)


def analyse(name, unit, D, who, age, cov, extra, a_tmpl, rng, frontal):
    """D: distance matrix among identity photos; who/age per photo; cov: yaw, pitch, blendshapes per photo;
    extra: dict rung -> array of pair distances (l0 keyed by identity); a_tmpl: to-template distance or None."""
    ids = list(dict.fromkeys(who))
    N = len(who)
    same = who[:, None] == who[None, :]
    gap = np.abs(age[:, None] - age[None, :])
    off = ~np.eye(N, dtype=bool)
    nn = np.where(off, D, np.inf).argmin(1)
    hit = who[nn] == who
    res = {"unit": unit, "n_identities": len(ids), "n_photos": int(N)}
    per = {k: [] for k in ("rank1", "auc", "b", "c", "ratio", "L1", "L2", "L1u", "L2u", "L0", "L5")}
    for w in ids:
        m = who == w
        tu = np.triu_indices(m.sum(), 1)
        wi = D[np.ix_(m, m)][tu]
        bt = D[np.ix_(m, ~m)].ravel()
        g = gap[np.ix_(m, m)][tu]
        fr = (frontal[m][:, None] & frontal[m][None, :])[tu]  # A3: both photos as frontal as the kin photos
        per["rank1"].append(hit[m].mean())
        bs_ = rng.choice(bt, min(len(bt), 5000), replace=False)
        per["auc"].append(float(np.mean(wi[:, None] < bs_[None, :])))
        per["b"].append(wi.mean()), per["c"].append(bt.mean()), per["ratio"].append(bt.mean() / wi.mean())
        per["L1u"].append(np.median(wi[g <= 1]) if np.any(g <= 1) else np.nan)
        per["L2u"].append(np.median(wi[g >= 10]) if np.any(g >= 10) else np.nan)
        per["L1"].append(np.median(wi[fr & (g <= 1)]) if np.any(fr & (g <= 1)) else np.nan)
        per["L2"].append(np.median(wi[fr & (g >= 10)]) if np.any(fr & (g >= 10)) else np.nan)
        per["L0"].append(np.median(extra["l0"][w]) if len(extra["l0"].get(w, [])) else np.nan)
        per["L5"].append(np.median(a_tmpl[m]) if a_tmpl is not None else np.nan)
    chance = float(np.mean([(np.sum(who == w) - 1) / (N - 1) for w in who]))
    res["test1"] = {"rank1": boot_ci(per["rank1"], rng), "rank1_chance": round(chance, 4),
                    "verification_auc": boot_ci(per["auc"], rng)}
    res["spread"] = {"b_within": boot_ci(per["b"], rng), "c_between": boot_ci(per["c"], rng),
                     "d_ratio_c_over_b": boot_ci(per["ratio"], rng)}
    lad = {"L0_perturbed": boot_ci(per["L0"], rng, np.median), "L1_same_le1y": boot_ci(per["L1"], rng, np.median),
           "L2_same_ge10y": boot_ci(per["L2"], rng, np.median),
           "L3_siblings": boot_ci(extra["sib"], rng, np.median), "L3b_twins": boot_ci(extra["twin"], rng, np.median),
           "L4_strangers": boot_ci(extra["str"], rng, np.median)}
    if a_tmpl is not None:
        lad["L5_own_template"] = boot_ci(per["L5"], rng, np.median)
    res["ladder_median"] = lad
    res["ladder_unmatched_pose_secondary"] = {"L1_same_le1y": boot_ci(per["L1u"], rng, np.median),
                                              "L2_same_ge10y": boot_ci(per["L2u"], rng, np.median)}
    v ={k: (x[0] if x else np.nan) for k, x in lad.items()}
    res["H5_order"] = {"L0<L1<L2<L4": bool(v["L0_perturbed"] < v["L1_same_le1y"] < v["L2_same_ge10y"]
                                           < v["L4_strangers"]),
                       "L3<L4": bool(v["L3_siblings"] < v["L4_strangers"])}

    # nuisance model, per identity: pair distance ~ 1 + |d yaw| + |d pitch| + d expression + |d age| (decades)
    yaw, pitch, bs = cov

    def pairs(w):
        m = np.where(who == w)[0]
        i, j = np.triu_indices(len(m), 1)
        i, j = m[i], m[j]
        X = np.c_[np.ones(len(i)), np.abs(yaw[i] - yaw[j]) / 10.0, np.abs(pitch[i] - pitch[j]) / 10.0,
                  np.linalg.norm(bs[i] - bs[j], axis=1), gap[i, j] / 10.0]
        return D[i, j].astype(float), X
    co = per_identity_ols(pairs, ids)
    names = ["intercept_E3_noise_floor", "per_10deg_abs_dyaw", "per_10deg_abs_dpitch", "per_unit_dexpression",
             "per_decade_abs_dage"]
    res["nuisance_model"] = {n_: boot_ci(co[:, k], rng) for k, n_ in enumerate(names)}
    res["per_identity"] = {k: [round(float(x), 4) for x in v_] for k, v_ in per.items() if k in ("rank1", "b", "c")}
    return res, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", action="store_true", required=True, help="confirm preprocessing version P0")
    ap.add_argument("cpu")
    ap.add_argument("--labels-checked", action="store_true")
    ap.add_argument("--exclusions", default="exclusions_PRIVATE.json",
                    help="file in CPU_DIR/labels; other files are sensitivity variants")
    ap.add_argument("--tag", default="labels-A4", help="output folder suffix for this exclusion list")
    a = ap.parse_args()
    # runs on unchecked labels are kept next to the checked ones (STUDIES-042), never overwritten
    out = os.path.join(a.cpu, f"analysis-{a.tag}" if a.labels_checked else "analysis")
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(os.path.join(a.cpu, "jobs_PRIVATE.json")))
    mp = np.load(os.path.join(a.cpu, "mediapipe_PRIVATE.npz"))
    T = load_tddfa(a.cpu)
    ok = T["ok"] & (mp["status"] == "ok")
    n_excl = 0
    if a.labels_checked:  # amendment A4: the PI's marks plus the automatic identity and duplicate checks
        ex = json.load(open(os.path.join(a.cpu, "labels", a.exclusions)))["exclude"]
        bad = {e["j"] for e in ex}
        for j in jobs:
            if j["j"] in bad or j.get("src_j") in bad:
                ok[j["j"]] = False
        n_excl = len(bad)
    idj =np.array([j["j"] for j in jobs if j["group"] == "id" and j["primary"] and ok[j["j"]]])
    who = np.array([jobs[j]["id"] for j in idj])
    age = np.array([jobs[j]["age"] for j in idj], float)
    yaw, pitch = mp["pose"][idj, 0].astype(float), mp["pose"][idj, 1].astype(float)
    bs = mp["blendshapes"][idj][:, 1:].astype(float)
    pos = {int(j): k for k, j in enumerate(idj)}
    rng = np.random.default_rng(SEED)
    kin = np.array([j["j"] for j in jobs if j["group"] in ("sib", "twin", "str") and ok[j["j"]]])
    pose_sum = np.abs(mp["pose"][:, 0]) + np.abs(mp["pose"][:, 1])
    thr = float(np.percentile(pose_sum[kin], 90))  # A3: pose-matched L1 and L2
    frontal = pose_sum[idj] <= thr
    res = {"pose_match": {"abs_yaw_plus_abs_pitch_max_deg": round(thr, 2),
                          "identity_photos_kept": int(frontal.sum()), "of": int(len(idj))}, "protocol": "docs/PROTOCOL_photo_identity_spread.md", "preprocessing": "P0",
           "status": (f"labels checked ({a.tag}): {n_excl} identity photos excluded; A2 flags not in"
                      if a.labels_checked else "labels NOT yet checked by the PI; A2 flags not in"),
           "n_boot": N_BOOT, "seed": SEED, "format": "[estimate, ci95 low, ci95 high, n units]",
           "failed": {"tddfa": int((~T["ok"]).sum()), "mediapipe": int((mp["status"] != "ok").sum())}}

    def pair_groups(dfun, mirror_ok=True):
        ex = {"l0": {}, "sib": [], "twin": [], "str": []}
        for j in jobs:
            if j["group"] == "l0" and j["primary"] and ok[j["j"]] and ok[j["src_j"]]:
                if j["pert"] == "mirror" and not mirror_ok:
                    continue
                ex["l0"].setdefault(j["id"], []).append(dfun(j["src_j"], j["j"], j["pert"] == "mirror"))
        for g in ("sib", "twin", "str"):
            by = {}
            for j in jobs:
                if j["group"] == g:
                    by.setdefault(j["pair"], {})[j["side"]] = j["j"]
            ex[g] = np.array([dfun(p["a"], p["b"], False) for p in by.values() if ok[p["a"]] and ok[p["b"]]])
        return ex

    # ---- 3DDFA
    R = T["R"]

    def d3(i, j, mirror):
        rj = R[j]
        if mirror:
            rj = rj[T["mir"]] * np.array([-1.0, 1.0, 1.0], np.float32)
        return float(np.linalg.norm(R[i] - rj, axis=1).mean())
    D3 = dist_rows(R, idj, idj)
    a_t = np.linalg.norm(R[idj], axis=2).mean(1)
    r3, per3 = analyse("tddfa", "mm", D3, who, age, (yaw, pitch, bs), pair_groups(d3), a_t, rng, frontal)
    r3["a_to_template"] = boot_ci([np.median(a_t[who == w]) for w in dict.fromkeys(who)], rng, np.median)
    r3["bfm_iod_mm"] = round(T["iod"], 2)

    # test 5: regional signed displacement vs age, per identity, then averaged
    regs = region_masks(T["head"])
    dn = np.einsum("pvk,vk->pv", R[idj].astype(np.float64), T["n"])
    expr = np.linalg.norm(bs, axis=1)
    _, _, Vt = np.linalg.svd(bs - bs.mean(0), full_matrices=False)
    bpc = (bs - bs.mean(0)) @ Vt[:10].T
    mri = json.load(open(MRI))["simon_fixed_effect"]
    ids = list(dict.fromkeys(who))
    t5 = {}
    for g, mk in regs.items():
        y_all = dn[:, mk].mean(1)

        def f_proto(w, y_all=y_all):
            m = who == w
            return y_all[m], np.c_[np.ones(m.sum()), age[m] / 10.0, np.abs(yaw[m]) / 10.0, np.abs(pitch[m]) / 10.0,
                                   expr[m]]

        def f_expr(w, y_all=y_all):
            m = who == w
            return y_all[m], np.c_[np.ones(m.sum()), age[m] / 10.0, yaw[m] / 10.0, pitch[m] / 10.0, bpc[m]]
        b1 = per_identity_ols(f_proto, ids)[:, 1]
        b2 = per_identity_ols(f_expr, ids)[:, 1]
        t5[g] = {"n_vertices": int(mk.sum()), "slope_mm_per_decade_protocol_model": boot_ci(b1, rng),
                 "slope_mm_per_decade_with_10_blendshape_pcs_exploratory": boot_ci(b2, rng),
                 "mri_beta_mm_per_decade": round(mri[g]["beta_mm_per_decade"], 3),
                 "mri_ci95": [round(x, 3) for x in mri[g]["beta_ci95"]]}
    agree = sum(np.sign(t5[g]["slope_mm_per_decade_protocol_model"][0]) == np.sign(t5[g]["mri_beta_mm_per_decade"])
                for g in t5)
    r3["test5_ageing"] = {"regions": t5, "regions_sign_agree_with_mri": int(agree), "of": len(t5),
                          "note": "photo residuals are after similarity alignment to the template (scale removed); "
                                  "the MRI betas are one person's skin displacement after affine skull registration"}
    res["tddfa"] = r3

    # ---- MediaPipe 2D baseline
    L = mp["L"]
    Dm = procrustes2d_matrix(L, idj)

    def dm(i, j, mirror):
        return float(procrustes2d_matrix(L, np.array([i, j]))[0, 1])
    rm, perm = analyse("mediapipe2d", "IOD", Dm, who, age, (yaw, pitch, bs), pair_groups(dm, mirror_ok=False), None,
                       rng, frontal)
    res["mediapipe_2d_baseline"] = rm
    d_r1 = np.array(per3["rank1"]) - np.array(perm["rank1"])
    res["H3_rank1_tddfa_minus_2d"] = boot_ci(d_r1, rng)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)

    # ---- face-free figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for k, (r, t) in enumerate([(r3, "3DDFA-V2, identity residual (mm)"),
                                (rm, "MediaPipe 2D landmarks (IOD)")]):
        lad = {n_: v for n_, v in r["ladder_median"].items() if v}
        xs = np.arange(len(lad))
        est = np.array([v[0] for v in lad.values()])
        lo, hi = np.array([v[1] for v in lad.values()]), np.array([v[2] for v in lad.values()])
        ax[k].errorbar(xs, est, yerr=[est - lo, hi - est], fmt="o", capsize=4)
        ax[k].set_xticks(xs, [n_.replace("_", "\n", 1) for n_ in lad], fontsize=8)
        ax[k].set_ylabel("median pair distance")
        t1 = r["test1"]
        ax[k].set_title(f"{t}\nrank-1 {t1['rank1'][0]:.2f} [{t1['rank1'][1]:.2f}, {t1['rank1'][2]:.2f}], chance "
                        f"{t1['rank1_chance']:.2f}; between/within {r['spread']['d_ratio_c_over_b'][0]:.2f}",
                        fontsize=9)
    gs = list(t5)
    b = np.array([t5[g]["slope_mm_per_decade_protocol_model"][:3] for g in gs])
    m_ = np.array([[t5[g]["mri_beta_mm_per_decade"], *t5[g]["mri_ci95"]] for g in gs])
    xs = np.arange(len(gs))
    ax[2].errorbar(xs - .12, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], fmt="o", capsize=3,
                   label="3DDFA on photos, 20 people")
    ax[2].errorbar(xs + .12, m_[:, 0], yerr=[m_[:, 0] - m_[:, 1], m_[:, 2] - m_[:, 0]], fmt="s", capsize=3,
                   label="MRI, one person (analysis-v6)")
    ax[2].axhline(0, color="grey", lw=.8)
    ax[2].set_xticks(xs, gs, fontsize=8)
    ax[2].set_ylabel("change along the surface normal (mm per decade)")
    ax[2].legend(fontsize=8)
    ax[2].set_title("Ageing by region", fontsize=9)
    col = plt.cm.tab10(np.arange(len(gs)))
    ax[3].scatter(T["u"][:, 0], T["u"][:, 1], s=1, c="lightgrey")
    for c_, g in zip(col, gs):
        ax[3].scatter(T["u"][regs[g], 0], T["u"][regs[g], 1], s=1, color=c_, label=f"{g} ({int(regs[g].sum())})")
    ax[3].set_aspect("equal")
    ax[3].axis("off")
    ax[3].legend(fontsize=7, markerscale=6, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    ax[3].set_title("Regions on the BFM mean shape (MRI-arm rules)", fontsize=9)
    fig.suptitle(res["status"], fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ladder_facefree.png"), dpi=110)
    slim = {k: v for k, v in res.items()}
    print(json.dumps({"tddfa": {k: r3[k] for k in ("test1", "spread", "ladder_median", "H5_order", "nuisance_model",
                                                    "a_to_template")},
                      "t5": {g: [t5[g]["n_vertices"], t5[g]["slope_mm_per_decade_protocol_model"],
                                 t5[g]["slope_mm_per_decade_with_10_blendshape_pcs_exploratory"],
                                 t5[g]["mri_beta_mm_per_decade"]] for g in t5},
                      "sign_agree": int(agree),
                      "mp2d": {k: rm[k] for k in ("test1", "spread", "ladder_median", "H5_order", "nuisance_model")},
                      "H3": res["H3_rank1_tddfa_minus_2d"], "failed": slim["failed"]}))


if __name__ == "__main__":
    main()
