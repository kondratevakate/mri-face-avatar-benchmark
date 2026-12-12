"""A2 signed-error profile from already aligned level-C samples.

Inputs must supply signed point-to-plane errors and the associated nearest
MRI reference vertices in world mm. This tool does not infer missing profiles
from regional medians or run registration. Gaussian smoothing is restricted
to the forehead mask. Height bands are descriptive, post hoc comparisons.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ageing_delta import region_masks, to_head
from method_table import output_directory


def profile(sample_world, signed_error, o, axes, *, edges_mm, sigma_mm, level):
    if level != "C":
        raise ValueError("A2 profiles require explicitly aligned level C")
    xyz, error = np.asarray(sample_world,float), np.asarray(signed_error,float)
    edges = np.asarray(edges_mm,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or error.shape!=(len(xyz),):
        raise ValueError("Coordinates and signed errors must have matching sample counts")
    if len(edges)<2 or not np.isfinite(edges).all() or not np.all(np.diff(edges)>0) or sigma_mm<=0 or not np.isfinite(sigma_mm):
        raise ValueError("Specify increasing height edges and positive Gaussian sigma")
    axes=np.asarray(axes,float)
    if axes.shape!=(3,3) or not np.allclose(axes@axes.T,np.eye(3),atol=1e-5):
        raise ValueError("Head axes must be orthonormal")
    o=np.asarray(o,float)
    if o.shape!=(3,) or not np.isfinite(o).all():
        raise ValueError("Head origin must be a finite 3-vector")
    head=to_head(xyz,o,axes)
    keep=region_masks(head)["forehead"] & np.isfinite(error) & np.isfinite(head).all(axis=1)
    y, d=head[keep,1],error[keep]
    result=[]
    for low,high in zip(edges[:-1],edges[1:]):
        band=(y>=low)&(y<high)
        center=(low+high)/2
        # Truncated Gaussian, normalized within the anatomical mask. No box
        # filter, zero padding across the mask, or smoothing over missing rows.
        support=np.abs(y-center)<=3*sigma_mm
        weights=np.exp(-.5*((y[support]-center)/sigma_mm)**2)
        smooth=float(np.dot(weights,d[support])/weights.sum()) if len(weights) else None
        result.append({"low_mm":float(low),"high_mm":float(high),"n_samples":int(band.sum()),
                       "median_signed_mm":float(np.median(d[band])) if band.any() else None,
                       "median_abs_mm":float(np.median(np.abs(d[band]))) if band.any() else None,
                       "gaussian_signed_mm":smooth})
    return result


def criteria_table(evidence):
    """Retain author decisions and the four A2 criteria without inventing tests."""
    required={"same_session","between_session","jaw","posture"}
    if set(evidence)!=required:
        raise ValueError("Supply all four A2 criterion records")
    rows=[]
    for key in ("same_session","between_session","jaw","posture"):
        item=evidence[key]
        for field in ("source","status","evidence","limitation"):
            if not item.get(field):
                raise ValueError(f"{key}: missing {field}")
        rows.append({"criterion":key,**item})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","data-root","out"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--edges-mm",type=float,nargs="+",required=True)
    parser.add_argument("--sigma-mm",type=float,required=True)
    args=parser.parse_args()
    manifest=Path(args.manifest).resolve()
    spec=json.loads(manifest.read_text())
    outputs=[]
    for item in spec["inputs"]:
        path=(manifest.parent/item["path"]).resolve()
        with np.load(path,allow_pickle=False) as arrays:
            bands=profile(arrays["sample_world"],arrays["signed_error"],arrays["o"],arrays["H"],
                          edges_mm=args.edges_mm,sigma_mm=args.sigma_mm,level=item["level"])
        outputs.append({"method":item["method"],"scan":item["scan"],"view":item["view"],
                        "source":item["path"],"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bands":bands})
    result={"schema":"forehead-profile-v1","settings":vars(args),"profiles":outputs,
            "criteria":criteria_table(spec["criteria"]),
            "missing_profiles":not bool(outputs),
            "scope":"post hoc avatar comparison; pre-A1 MRI stability is provisional"}
    out=output_directory(args.data_root,args.out)
    (out/"forehead_profile.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"n_profiles":len(outputs),"n_criteria":len(result["criteria"])}))


if __name__=="__main__":
    main()
