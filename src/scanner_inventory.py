"""Per-session scanner inventory for SIMON T1w: vendor, model, site, field, vendor distortion-correction flag, and
where the head sits relative to the header origin (the magnet isocentre when the header is scanner-native).

Distortion-correction flag (read from BIDS sidecars written by dcm2niix; no DICOMs are present locally):
- Siemens: ImageType token ND (no correction), DIS2D (2D in-plane correction) or DIS3D (3D correction).
- Philips and GE: the sidecars carry no standard field for gradient nonlinearity correction; reported as
  "not_recorded" (never assumed on or off).

Header origin: dcm2niix keeps DICOM patient coordinates, so world (0, 0, 0) is the scanner reference point.
`origin_to_head_centre_mm` is the distance from world (0, 0, 0) to the centre of the head mask; a value of a few cm
is consistent with an isocentre origin, while sessions converted by other tools (e.g. MINC-era, no
ConversionSoftware) may have a recentred origin and are flagged `header_native = False`.

Usage: python scanner_inventory.py BIDS_SUB_DIR OUT_CSV
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

SIEMENS_FLAGS = ("ND", "DIS2D", "DIS3D")


def distortion_flag(sidecar):
    """Vendor distortion-correction state as written in the sidecar; never guessed."""
    vendor = (sidecar.get("Manufacturer") or "").lower()
    if "siemens" in vendor:
        it = sidecar.get("ImageType")
        if not it:
            return "not_recorded"
        hits = [t for t in it if t in SIEMENS_FLAGS]
        if len(hits) != 1:
            return "not_recorded" if not hits else "ambiguous:" + "+".join(hits)
        return hits[0]
    return "not_recorded"


def parse_name(path):
    m = re.search(r"ses-(\d+)_(?:acq-([^_]+)_)?(?:run-(\d+)_)?T1w", os.path.basename(path))
    if not m:
        raise ValueError(f"unexpected T1w name: {os.path.basename(path)}")
    return int(m.group(1)), m.group(2) or "", int(m.group(3)) if m.group(3) else 1


def head_geometry(nii_path):
    """Head-mask centre in world RAS (mm) and its distance to world (0,0,0); the same threshold rule as the meshes."""
    import nibabel as nib
    from scipy import ndimage as ndi
    img = nib.load(nii_path)
    a = np.asarray(img.dataobj, dtype=np.float32)
    if a.ndim == 4:
        a = a[..., 0]
    head = ndi.gaussian_filter(a, 1) > 0.15 * np.percentile(a, 99)
    idx = np.argwhere(head)
    if len(idx) == 0:
        raise ValueError(f"empty head mask: {os.path.basename(nii_path)}")
    c_vox = idx.mean(0)
    c = img.affine[:3, :3] @ c_vox + img.affine[:3, 3]
    vox = np.sqrt((img.affine[:3, :3] ** 2).sum(0))
    return c, float(np.linalg.norm(c)), a.shape, vox, int(img.header["qform_code"]), int(img.header["sform_code"])


def main():
    sub_dir, out_csv = sys.argv[1], sys.argv[2]
    rows = []
    for js in sorted(glob.glob(os.path.join(sub_dir, "ses-*", "anat", "*_T1w.json"))):
        nii = js[:-5] + ".nii.gz"
        sc = json.load(open(js, encoding="utf-8"))
        ses, acq, run = parse_name(js)
        rec = {"session": ses, "acq": acq, "run": run, "date": sc.get("AcquisitionDateTime", sc.get("AcquisitionDate", ""))[:10],
               "manufacturer": sc.get("Manufacturer", ""), "model": sc.get("ManufacturersModelName", ""),
               "institution": sc.get("InstitutionName", ""), "station": sc.get("StationName", ""),
               "serial": sc.get("DeviceSerialNumber", ""), "field_T": sc.get("MagneticFieldStrength", ""),
               "software": sc.get("SoftwareVersions", ""), "converter": sc.get("ConversionSoftware", ""),
               "acq_type": sc.get("MRAcquisitionType", ""), "image_type": "|".join(sc.get("ImageType", []) or []),
               "scan_options": sc.get("ScanOptions", ""), "distortion_correction": distortion_flag(sc),
               "patient_position": sc.get("PatientPosition", "")}
        if os.path.isfile(nii):
            c, d, shape, vox, qc, sf = head_geometry(nii)
            rec.update({"head_centre_ras": " ".join(f"{x:.1f}" for x in c), "origin_to_head_centre_mm": round(d, 1),
                        "shape": "x".join(map(str, shape)), "voxel_mm": " ".join(f"{x:.2f}" for x in vox),
                        "qform_code": qc, "sform_code": sf})
        else:
            rec["origin_to_head_centre_mm"] = "missing_nifti"
        rec["header_native"] = bool(rec["converter"]) and isinstance(rec["origin_to_head_centre_mm"], float) \
            and rec["origin_to_head_centre_mm"] < 80.0
        rows.append(rec)
        print(ses, run, rec["model"], rec["distortion_correction"], rec["origin_to_head_centre_mm"], flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
