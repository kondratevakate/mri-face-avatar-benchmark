"""Amendment A1 (standard part): affine cranium fit and its CLI switch in ageing_delta."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ageing_delta as ad  # noqa: E402


def test_cranium_model_flag_is_explicit_and_validated():
    assert ad.pop_cranium_model(["x", "o", "r", "1"]) == (["x", "o", "r", "1"], "rigid")
    assert ad.pop_cranium_model(["x", "o", "--cranium-model", "affine", "1"]) == (["x", "o", "1"], "affine")
    with pytest.raises(ValueError):
        ad.pop_cranium_model(["x", "--cranium-model", "poly3"])


def test_affine_summary_reads_scale_and_rotation():
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.02, 1.0, 0.99])
    r = ad.affine_summary(M.ravel())
    assert np.allclose(sorted(r["scales"]), [0.99, 1.0, 1.02], atol=1e-9)
    assert abs(r["rot_deg"] - 10) < 1e-6


def test_cranium_affine_recovers_a_known_anisotropic_scaling():
    """A textured ellipsoid 'head' scaled 3 % along one axis (a gradient-calibration error) is recovered from a
    rigid identity start; a rigid fit cannot absorb it."""
    import SimpleITK as sitk
    rng = np.random.default_rng(0)
    n = 64
    z, y, x = np.mgrid[:n, :n, :n].astype(float) - n / 2
    head = ((x / 24) ** 2 + (y / 20) ** 2 + (z / 22) ** 2) < 1
    from scipy import ndimage
    tex = ndimage.gaussian_filter(rng.normal(size=(n, n, n)), 2)
    arr = (head * (100 + 40 * tex)).astype(np.float32)
    ref = sitk.GetImageFromArray(arr)
    ref.SetSpacing((2.0, 2.0, 2.0))
    ref.SetOrigin((-64.0, -64.0, -64.0))
    A = sitk.AffineTransform(3)
    A.SetMatrix((1.03, 0, 0, 0, 1, 0, 0, 0, 1))
    mov = sitk.Resample(ref, ref, A.GetInverse(), sitk.sitkLinear, 0.0)
    mask = sitk.GetImageFromArray(ndimage.binary_dilation(head, iterations=3).astype(np.uint8))
    mask.CopyInformation(ref)
    T0 = sitk.Euler3DTransform()
    T, _ = ad.cranium_affine(ref, mov, mask, T0)
    s = ad.affine_summary(T.GetMatrix())["scales"]
    assert abs(max(s) - 1 / 1.03) < 0.01 or abs(max(s) - 1.03) < 0.01, s
