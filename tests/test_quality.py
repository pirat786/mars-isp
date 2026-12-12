"""Quality regression tests, including noncontiguous overlap strips."""
import math

import numpy as np
import pytest

import mars_isp as mars
import quality_reference as ref


@pytest.mark.parametrize("shape", [(7, 7), (15, 17, 1), (12, 9, 2), (17, 13, 3), (9, 10, 4)])
@pytest.mark.parametrize("dtype,peak", [(np.uint8, 255), (np.uint16, 65535), (np.float32, 1)])
def test_accuracy(shape, dtype, peak):
    rng = np.random.default_rng(42)
    a, b = [(rng.random(shape)*peak).astype(dtype)[:, ::-1] for _ in range(2)]
    error = ref.mse(a, b)
    assert mars.mse(a, b) == pytest.approx(error, rel=1e-12)
    assert mars.psnr(a, b) == pytest.approx(10*math.log10(peak**2/error), abs=1e-12)
    assert mars.ssim(a, b) == pytest.approx(ref.ssim(a, b, peak), abs=1e-11)
    assert mars.ssim(a, a) == pytest.approx(1, abs=1e-12)
    assert mars.psnr(a, a) == math.inf
    if a.ndim == 2 or a.shape[-1] in (1, 3):
        assert mars.seam_metrics(a, b) == pytest.approx(ref.seam(a, b), abs=1e-9)


def test_seam_bias_and_shift():
    a = np.zeros((90, 600, 3), np.uint8)
    a[:, 300:] = 100
    assert mars.seam_metrics(a, a+10) == pytest.approx(
        dict(bias=10, mae=10, rmse=10, gradient_mae=0), abs=1e-10)
    shifted = np.roll(a, 1, axis=1)
    result = mars.seam_metrics(a, shifted)
    assert result == pytest.approx(ref.seam(a, shifted), abs=1e-10)
    assert result["gradient_mae"] > 0
    assert mars.seam_metrics(a[:1, :1], a[:1, :1])["gradient_mae"] == 0


def test_parallel_and_sensor_range():
    a = np.random.default_rng(2).integers(0, 1024, (310, 501), dtype=np.uint16)
    b = np.roll(a, 2, axis=0)
    assert mars.ssim(a, b, data_range=1023) == pytest.approx(ref.ssim(a, b, 1023), abs=1e-11)
    assert mars.psnr(a, b, data_range=1023) == pytest.approx(10*math.log10(1023**2/ref.mse(a, b)))
    assert mars.seam_metrics(a, b) == pytest.approx(ref.seam(a, b))


def test_invalid_inputs():
    a = np.zeros((9, 11), np.float32)
    for fn in (mars.mse, mars.psnr, mars.ssim, mars.seam_metrics):
        for other in (a[:-1], a.astype(np.uint8), a+np.nan, a+np.inf):
            with pytest.raises(ValueError):
                fn(a, other)
    for fn in (mars.psnr, mars.ssim):
        for value in (0, -1, np.nan, np.inf):
            with pytest.raises(ValueError):
                fn(a, a, data_range=value)
    with pytest.raises(ValueError):
        mars.ssim(a[:6], a[:6])
    rgba = np.zeros((9, 11, 4), np.uint8)
    with pytest.raises(ValueError):
        mars.seam_metrics(rgba, rgba)
