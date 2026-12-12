"""Parity with the NumPy reference and the existing ISP finish stage."""
import numpy as np
import pytest

import mars_isp as mars
from bench_linear import GAINS, M, EXPOSURE, reference


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("width", [1, 8, 9, 17, 81])
def test_linear_rgb(dtype, width):
    rng = np.random.default_rng(width)
    src = rng.integers(0, 256, (11, width, 3)).astype(dtype)
    if dtype == np.float32:
        src -= np.float32(15.25)
    out = np.empty(src.shape, np.float32)
    assert mars.apply_linear_rgb(src, GAINS, M, exposure=EXPOSURE, white_level=255, out=out) is out
    np.testing.assert_array_equal(out, reference(src))
    finished = mars.finish_still_rgb(src, GAINS, M, EXPOSURE, np.arange(256, dtype=np.uint8), 255)
    np.testing.assert_array_equal((out + .5).astype(np.uint8), finished)
    plain = mars.apply_linear_rgb(src, matrix=M.ravel(), white_level=255, use_ccm=False, exposure=2)
    np.testing.assert_array_equal(plain, np.clip(src.astype(np.float32)*2, 0, 255))


def test_threshold_and_neutrals():
    ramp = np.repeat(np.arange(1024, dtype=np.uint16)[None, :, None], 3, axis=2)
    np.testing.assert_array_equal(mars.apply_linear_rgb(ramp, white_level=1023), ramp)
    src = np.array([[[.5, .5, .75], [.5, .51, .75]]]*9, np.float32).reshape(1, 18, 3)
    result = mars.apply_linear_rgb(src, matrix=np.diag([0, 1, 0]), highlight_threshold=.5)
    np.testing.assert_array_equal(result[:, 1::2], src[:, 1::2])
    np.testing.assert_array_equal(result[:, ::2, [0, 2]], 0)


def test_invalid_linear():
    src = np.ones((3, 17, 3), np.float32)
    for kwargs in (dict(white_level=0), dict(exposure=-1), dict(exposure=np.inf),
                   dict(gains=(1, 2)), dict(gains=(1, -1, 1)), dict(matrix=[1]*3),
                   dict(matrix=[np.nan]*9), dict(highlight_threshold=1.1), dict(out=src)):
        with pytest.raises(ValueError):
            mars.apply_linear_rgb(src, **kwargs)
    src[1, 2, 0] = np.nan
    with pytest.raises(ValueError):
        mars.apply_linear_rgb(src)


def test_exposure_ev():
    raw = np.full((64, 64), 100, np.uint16)
    opts = dict(raw_steps=(), post_steps=(), demosaic="ea", awb=False)
    pipe = mars.IspPipeline(**opts, exposure_ev=1, lift=1)
    restored = mars.IspPipeline.from_dict(pipe.to_dict())
    assert "+1 EV" in restored.describe()
    np.testing.assert_array_equal(restored.run(raw), mars.IspPipeline(**opts, lift=2).run(raw))
    assert np.any(restored.run(raw) != mars.IspPipeline(**opts, lift=1).run(raw))
    with pytest.raises(ValueError):
        mars.IspPipeline(exposure_ev=np.nan)
    restored.exposure_ev = 150
    with pytest.raises(ValueError):
        restored.run(raw)
