"""RAW calibration against independent per-phase NumPy calculations."""
import numpy as np
import pytest
import mars_isp as mars


@pytest.mark.parametrize("pattern", ["RGGB", "GRBG", "GBRG", "BGGR"])
@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 4095)])
@pytest.mark.parametrize("balance", [False, True])
def test_raw_calibration(pattern, dtype, white, balance):
    rng = np.random.default_rng(42)
    raw = rng.integers(white + 1, size=(517, 1082), dtype=dtype)[:, ::2]
    dark = rng.integers(32, size=raw.shape).astype(np.float32)
    flat = rng.integers(white + 1, size=raw.shape, dtype=dtype)
    flat[:2, :2] = white
    flat[2:4, 2:4] = 0
    signal = np.maximum(0, raw.astype(float) - dark)
    corrected = flat.astype(float) - dark
    valid = (corrected > 0) & (flat < white)
    tiles = [(slice(i // 2, None, 2), slice(i % 2, None, 2)) for i in range(4)]
    means = [corrected[t][valid[t]].mean() for t in tiles]
    if balance:
        a, b = [i for i, c in enumerate(pattern) if c == "G"]
        means[a] = means[b] = (means[a] + means[b]) / 2
    for t, mean in zip(tiles, means):
        good = valid[t]
        signal[t][good] *= np.minimum(mean / corrected[t][good], 2.5)
    expected = np.minimum(np.floor(signal + 0.5), white).astype(dtype)
    out = np.empty_like(raw)
    actual = mars.calibrate_raw(raw, dark=dark, flat=flat, white_level=white, max_gain=2.5,
                                pattern=pattern, equalize_green=balance, out=out)
    assert actual is out
    np.testing.assert_array_equal(out, expected)


def test_dark_stacker_and_flat_only():
    raw = np.full((4, 4), 20, np.uint16)
    stack = mars.RawStacker()
    for level in [1, 10, 11, 99]:
        stack.add(np.full_like(raw, level))
    np.testing.assert_array_equal(mars.calibrate_raw(raw, dark=stack.result()), 10)
    np.testing.assert_array_equal(mars.calibrate_raw(raw, flat=raw), raw)


def test_calibration_validation():
    raw = np.full((4, 4), 100, np.uint16)
    dark = np.zeros_like(raw)
    for kwargs in [{}, dict(dark=dark, out=dark), dict(flat=raw, out=raw),
                   dict(dark=dark, equalize_green=True), dict(flat=dark),
                   dict(flat=raw, max_gain=0.1), dict(dark=dark[:2]),
                   dict(flat=raw, white_level=100), dict(dark=dark, pattern="invalid"),
                   dict(dark=np.full_like(raw, np.nan, dtype=np.float32))]:
        with pytest.raises(ValueError):
            mars.calibrate_raw(raw, **kwargs)
    assert not dark.any()
    np.testing.assert_array_equal(raw, 100)
