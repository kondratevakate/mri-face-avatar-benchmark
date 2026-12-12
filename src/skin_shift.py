"""How far does the skin extraction itself move the MRI skin surface (mm)? Backlog item of 2026-11-23.

Two parts, both local and cheap:

synthetic  Balls of known radius (5, 10, 15, 30, 80 mm) and a flat half-space, built at 1 mm voxels with
           partial volume (linear in the signed distance), an acquisition blur and noise, then meshed with each config in
           VARIANTS. Signed error = median distance of the mesh from the true surface (+ = outside).
           The acquisition blur (PSF_SIGMA_MM) and noise (NOISE_FRAC) are stated assumptions, not measured values.
real       One SIMON T1 (run-1 of a session) meshed with each variant; signed point-to-plane distance from the
           t1_v1 surface to the variant surface per facial region (same scan, same coordinates, no registration).

Every variant is an explicit, named mesh config registered here; nothing falls back to a default.

Usage:
  python skin_shift.py synthetic OUT_DIR
  python skin_shift.py real OUT_DIR REF_MESH_DIR SES          (e.g. REF_MESH_DIR = .../render-grid-20261105/simon_s099)
  python skin_shift.py reference OUT_REF_DIR REF_MESH_DIR NAME  (variant reference mesh, same head frame)
  python skin_shift.py ageing OUT_DIR OUT_REF_DIR ROW [ROW ...] --mesh-config NAME   (ageing_delta with a variant)
Prints aggregates only.
"""
import glob, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mrirender as mr

BASE = "t1_v1"
VARIANTS = {}
for thr in (0.10, 0.15, 0.20):
    for ms in (0.5, 1.0, 1.5):
        name = f"skinshift_thr{thr:.2f}_ms{ms:.1f}"
        VARIANTS[name] = {**mr.MESH_CONFIGS[BASE], "rel_thr": thr, "mask_sigma_mm": ms}
mr.MESH_CONFIGS.update(VARIANTS)
assert mr.MESH_CONFIGS["skinshift_thr0.15_ms1.0"] == mr.MESH_CONFIGS[BASE]  # the base config is one of the grid
# Synthetic shapes only: the skin-marker removal deletes a small ball as a compact protrusion, so the synthetic
# variants switch it off (it removes blobs, it does not move the remaining surface).
SYN_VARIANTS = {k + "_nomarkers": {**c, "remove_markers": False} for k, c in VARIANTS.items()}
mr.MESH_CONFIGS.update(SYN_VARIANTS)
# Axial hole filling (QC 2026-11-23: at 0.20 the 3D filling leaves an inner shell under the forehead). The 0.15 one is
# the control: on a mask that is already solid it must not move the skin.
FILL_VARIANTS = {f"skinshift_thr{t:.2f}_ms1.0_fill": {**VARIANTS[f"skinshift_thr{t:.2f}_ms1.0"], "fill_axial_2d": True}
                 for t in (0.10, 0.15, 0.20)}
mr.MESH_CONFIGS.update(FILL_VARIANTS)

PSF_SIGMA_MM = 0.5   # assumption: acquisition blur of a 1 mm T1 (stated, not measured)
NOISE_FRAC = 0.02    # assumption: noise SD as a fraction of the tissue intensity
RADII_MM = (5.0, 10.0, 15.0, 30.0, 80.0)


def _volume(kind, r, rng):
    """Tissue = 1000, air = 0, 1 mm voxels, partial volume linear in the signed distance, then PSF blur and noise."""
    from scipy import ndimage as ndi
    if kind == "ball":
        n = int(2 * r + 24)
        c = (n - 1) / 2 + 0.3  # centre off the voxel grid
        g = np.arange(n, dtype=np.float32)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij", sparse=True)
        dist = np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2)
        frac = np.clip(r - dist + 0.5, 0, 1)  # partial volume from the signed distance to the sphere
        truth = {"center": [c, c, c], "radius": r}
    else:  # flat half-space: tissue for x < x0 (x0 between voxel centres)
        n = 64
        x0 = 31.3
        x = np.arange(n)
        frac = np.clip(x0 + 0.5 - x, 0, 1)[:, None, None] * np.ones((1, n, n))
        truth = {"plane_x": x0}
    a = 1000.0 * frac
    a = ndi.gaussian_filter(a, PSF_SIGMA_MM)
    a = a + rng.normal(0, NOISE_FRAC * 1000.0, a.shape)
    return np.clip(a, 0, None).astype(np.float32), truth


def synthetic(out_dir):
    import nibabel as nib
    rng = np.random.default_rng(0)
    rows = []
    shapes = [("ball", r) for r in RADII_MM] + [("flat", None)]
    for kind, r in shapes:
        a, truth = _volume(kind, r, rng)
        p = os.path.join(out_dir, f"synthetic_{kind}_{r}.nii.gz")
        nib.save(nib.Nifti1Image(a, np.eye(4)), p)
        for name in SYN_VARIANTS:
            t0 = time.time()
            v, f = mr.head_mesh(p, name)
            if kind == "ball":
                d = np.linalg.norm(v - np.array(truth["center"]), axis=1) - truth["radius"]
            else:
                n_ = mr.vertex_normals(v, f)
                face = np.abs(n_[:, 0]) > 0.95  # the flat face only, not the box edges
                face &= np.abs(v[:, 1] - 31.5) < 20
                face &= np.abs(v[:, 2] - 31.5) < 20
                d = v[face, 0] - truth["plane_x"]
                d = d[np.abs(d) < 5]
            rows.append({"shape": kind, "radius_mm": r, "config": name, "signed_median_mm": round(float(np.median(d)), 3),
                         "p10_mm": round(float(np.quantile(d, .1)), 3), "p90_mm": round(float(np.quantile(d, .9)), 3),
                         "seconds": round(time.time() - t0, 1)})
            print(json.dumps(rows[-1]), flush=True)
        os.remove(p)
    meta = {"psf_sigma_mm": PSF_SIGMA_MM, "noise_frac": NOISE_FRAC, "voxel_mm": 1.0, "partial_volume": "linear in signed distance",
            "variants": SYN_VARIANTS, "base_config": BASE}
    json.dump({"meta": meta, "rows": rows}, open(os.path.join(out_dir, "synthetic.json"), "w"), indent=1)


def rigid_icp(P, tree, V, it=40):
    """Trimmed rigid ICP (same as t1_repeat_agreement.py, which runs at import and cannot be imported)."""
    Q = P.copy()
    for _ in range(it):
        Qs = Q[::3]
        _, j = tree.query(Qs, workers=-1)
        q = V[j]
        r = np.linalg.norm(Qs - q, axis=1)
        k = r <= np.quantile(r, 0.9)
        a, b = Qs[k], q[k]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        Rm = U @ D @ Vt
        Q = (Q - ma) @ Rm.T + mb
    return Q


def real(out_dir, ref_dir, ses):
    from scipy.spatial import cKDTree
    from ageing_delta import region_masks
    data = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")
    hits = glob.glob(os.path.join(data, "brain_images", "SIMON_data", "SIMON_BIDS", "*", ses, "anat", "*run-1*_T1w.nii.gz"))
    if len(hits) != 1:
        raise SystemExit(f"expected one run-1 T1 for {ses}, found {len(hits)}")
    t1 = hits[0]
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    ref_v = ref["v_world"].astype(np.float64)
    ref_tree = cKDTree(ref_v)
    t0 = time.time()
    v0, f0 = mr.head_mesh(t1, BASE)
    n0 = mr.vertex_normals(v0, f0)
    print(json.dumps({"base_mesh_s": round(time.time() - t0, 1), "verts": int(len(v0))}), flush=True)
    v0_ref = rigid_icp(v0 - v0.mean(0) + ref_v.mean(0), ref_tree, ref_v)  # labels only
    fit = float(np.median(ref_tree.query(v0_ref, workers=-1)[0]))
    if fit > 3.0:
        raise SystemExit(f"reference fit failed ({fit:.2f} mm): region labels unreliable")
    regs = region_masks((v0_ref - ref["o"]) @ ref["H"].T)
    front = v0[:, 1] > v0[:, 1].max() - 60
    rows = []
    for name in VARIANTS:
        t0 = time.time()
        v, _ = mr.head_mesh(t1, name)
        _, j = cKDTree(v).query(v0, workers=-1)
        d = np.einsum("ij,ij->i", n0, v[j] - v0)  # + = variant surface lies outside the t1_v1 surface
        d[np.abs(d) > 5] = np.nan
        row = {"ses": ses, "config": name, "seconds": round(time.time() - t0, 1),
               "face_signed_median_mm": round(float(np.nanmedian(d[front])), 3),
               "regions_signed_median_mm": {k: round(float(np.nanmedian(d[m])), 3) for k, m in regs.items() if m.sum() > 50}}
        np.savez_compressed(os.path.join(out_dir, f"real_{ses}_{name}_map.npz"), xyz=v0[front].astype(np.float32),
                            d=d[front].astype(np.float32))
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump({"meta": {"t1": os.path.basename(t1), "ref_fit_median_mm": round(fit, 2), "base_config": BASE,
                        "variants": VARIANTS}, "rows": rows},
              open(os.path.join(out_dir, f"real_{ses}.json"), "w"), indent=1)


def reference(out_dir, ref_dir, name):
    """Reference mesh for an ageing run with variant `name`: the same head frame (o, H) as ref_dir, skin re-extracted
    from the same T1 with `name`. Writes out_dir/mesh.npz and meta.json (t1, mesh_config, frame_from)."""
    data = os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET")
    ref = np.load(os.path.join(ref_dir, "mesh.npz"))
    meta = json.load(open(os.path.join(ref_dir, "meta.json")))
    hits = glob.glob(os.path.join(data, "brain_images", "SIMON_data", "SIMON_BIDS", "*", "*", "anat", meta["t1"]))
    if len(hits) != 1:
        raise SystemExit(f"expected one file {meta['t1']}, found {len(hits)}")
    v, f = mr.head_mesh(hits[0], name)
    np.savez_compressed(os.path.join(out_dir, "mesh.npz"), v_world=v.astype(np.float32), faces=f, o=ref["o"], H=ref["H"])
    json.dump({"t1": meta["t1"], "mesh_config": name, "frame_from": os.path.abspath(ref_dir)},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print(json.dumps({"ref": name, "verts": int(len(v))}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "ageing":  # python skin_shift.py ageing <ageing_delta.py arguments incl. --mesh-config NAME>
        import ageing_delta
        sys.argv = ["ageing_delta.py"] + sys.argv[2:]
        ageing_delta.main()
        sys.exit(0)
    os.makedirs(sys.argv[2], exist_ok=True)
    if sys.argv[1] == "synthetic":
        synthetic(sys.argv[2])
    elif sys.argv[1] == "reference":
        reference(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "real":
        real(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
