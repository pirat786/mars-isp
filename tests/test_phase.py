"""Translation direction, fractional precision, ambiguity and FFT reuse."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import mars_isp as mars
from phase_reference import bilinear, shift, correlate


@pytest.mark.parametrize("shape", [(64, 82), (97, 129), (128, 128, 3), (33, 75, 1)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_direction(shape, dtype):
    a = np.random.default_rng(42).integers(0, 250, shape).astype(dtype)
    b = np.roll(a, (-7, 11), axis=(0, 1))
    for left, right, sign in ((a, b, 1), (b, a, -1)):
        x, y, score = mars.phase_correlate(left, right)
        assert (x, y) == pytest.approx((11*sign, -7*sign), abs=1e-4)
        assert .98 < score <= 1


@pytest.mark.parametrize("dx,dy", [(5.25, -7.33), (-3.49, 2.52), (-.2, -.1), (0., .5)])
def test_fractional(dx, dy):
    a = np.random.default_rng(123).normal(size=(127, 163)).astype(np.float32)
    b = shift(a, dx, dy)
    result = mars.phase_correlate(a, b)
    assert result[:2] == pytest.approx((dx, dy), abs=.005)
    assert result == pytest.approx(correlate(a, b), abs=1e-4)


def test_edges_and_ambiguity():
    rng = np.random.default_rng(13)
    a = rng.normal(size=(192, 256)).astype(np.float32)
    assert mars.phase_correlate(a, np.roll(a, 128, axis=1))[0] == -128
    b = np.roll(a, (7, -13), axis=(0, 1))*1.4 + 8
    b[:7] = b[:, -13:] = 0
    x, y, score = mars.phase_correlate(a, b, window=True)
    assert (x, y) == pytest.approx((-13, 7), abs=.1)
    assert score > .4
    tiled = np.tile(a[:16, :16], (8, 8))
    assert mars.phase_correlate(tiled, np.roll(tiled, 3, 0))[2] < .01
    for flat in (np.zeros_like(a), np.ones_like(a), 1+a*1e-8):
        assert mars.phase_correlate(a, flat) == (0, 0, 0)
    assert mars.phase_correlate(a, rng.normal(size=a.shape).astype("f"))[2] < .1


def test_reuse_and_concurrency():
    def run(i):
        a = np.random.default_rng(i).normal(size=(100+i%2, 161)).astype("f")
        return mars.phase_correlate(a, np.roll(a, i, 1))[:2]
    with ThreadPoolExecutor(3) as pool:
        for i, result in enumerate(pool.map(run, range(9))):
            assert result == pytest.approx((i, 0), abs=.001)


def test_invalid():
    a = np.zeros((32, 32), np.float32)
    for b in (a[:-1], a.astype("uint8"), a+np.nan, a+np.inf):
        with pytest.raises(ValueError):
            mars.phase_correlate(a, b)
    for b in (a[:7], np.zeros((8, 8, 4), np.uint8)):
        with pytest.raises(ValueError):
            mars.phase_correlate(b, b)


def test_bilinear_interpolation():
    a = np.random.default_rng(42).normal(size=(192, 256)).astype("f")
    for x, y in ((-4.25, 2.45), (.65, -.2), (-3.81, -2.76)):
        dx, dy, _ = mars.phase_correlate(a, bilinear(a, x, y))
        assert np.hypot(dx-x, dy-y) < .1
