"""Independent integer 5x5 Malvar reference, including reflected edges."""
import numpy as np
import pytest

import mars_isp as mars


@pytest.mark.parametrize("pattern", ["RGGB", "GRBG", "GBRG", "BGGR"])
@pytest.mark.parametrize("out16", [False, True])
def test_fused_integer_highlights_match_standalone(pattern, out16):
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 1024, (83, 258), dtype=np.uint16)[:, ::2]
    original = raw.copy()
    gains = (1.75, 1., 2.28)
    matrix = np.array([[1.28, .09, -.37], [-.40, 1.90, -.50], [-.08, -.44, 1.52]], np.float32)
    opts = dict(white_level=1023., lut=mars.srgb_lut(1023., out16=out16),
                shade=(64., 41., .28, 12., 48., 0., 1.))
    rgb = mars.demosaic(np.ascontiguousarray(raw), pattern, method="malvar5x5")
    mars.neutralize_clipped(rgb, 1023., gains)
    expected = mars.finish_still_rgb(rgb, gains, matrix, 1., **opts)
    actual = mars.ops.finish_bayer_u16(raw, pattern, gains, matrix, **opts)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(raw, original)


def reference(raw, pattern):
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(raw.astype(np.int64), 2, mode="reflect"), (5, 5)
    )

    def apply(kernel):
        total = np.einsum("xyij,ij->xy", windows, kernel)
        return np.clip((total + 8) >> 4, 0, np.iinfo(raw.dtype).max).astype(raw.dtype)

    horizontal = np.array([[0, 0, 1, 0, 0], [0, -2, 0, -2, 0], [-2, 8, 10, 8, -2],
                           [0, -2, 0, -2, 0], [0, 0, 1, 0, 0]])
    h, v = apply(horizontal), apply(horizontal.T)
    g = apply([[0, 0, -2, 0, 0], [0, 0, 4, 0, 0], [-2, 4, 8, 4, -2],
               [0, 0, 4, 0, 0], [0, 0, -2, 0, 0]])
    opposite = apply([[0, 0, -3, 0, 0], [0, 4, 0, 4, 0], [-3, 0, 12, 0, -3],
                      [0, 4, 0, 4, 0], [0, 0, -3, 0, 0]])
    rgb = np.empty((*raw.shape, 3), dtype=raw.dtype)
    for index, color in enumerate(pattern):
        y, x = divmod(index, 2)
        planes = {"R": (raw, g, opposite), "B": (opposite, g, raw),
                  "G": (h, raw, v) if pattern[index ^ 1] == "R" else (v, raw, h)}
        for channel, plane in enumerate(planes[color]):
            rgb[y::2, x::2, channel] = plane[y::2, x::2]
    return rgb


@pytest.mark.parametrize("pattern", ["RGGB", "GRBG", "GBRG", "BGGR"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_malvar_matches_reference(pattern, dtype):
    rng = np.random.default_rng(42)
    cfg = mars.Config()
    for width in (5, 7, 8, 11, 12, 13, 20, 65):
        raw = rng.integers(np.iinfo(dtype).max + 1, size=(17, width), dtype=dtype)
        expected = reference(raw, pattern)
        for mode in ("scalar", "auto"):
            cfg.runtime.simd = mode
            with cfg.active():
                np.testing.assert_array_equal(mars.demosaic(raw, pattern, method="malvar5x5"), expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_legacy_is_scoped(dtype):
    raw = np.full((601, 1001), 100, dtype=dtype)
    raw[::2, 5] = 180
    cfg = mars.Config()
    cfg.runtime.legacy_malvar = True
    cfg.runtime.threads = 2

    def red():
        return mars.demosaic(raw, "RGGB", method="malvar5x5")[::2, 3, 0]

    np.testing.assert_array_equal(red(), 90)
    with cfg.active():
        expected = 105 if any(mars.simd_caps().values()) else 90
        np.testing.assert_array_equal(red(), expected)
        with mars.Config().active():
            np.testing.assert_array_equal(red(), 90)
        np.testing.assert_array_equal(red(), expected)
    np.testing.assert_array_equal(red(), 90)


def test_legacy_streaming_matches_full_frame():
    raw = np.random.default_rng(42).integers(1024, size=(361, 437), dtype=np.uint16)
    cfg = mars.Config()
    cfg.runtime.legacy_malvar = True
    cfg.runtime.threads = 3
    cfg.isp.awb.target_samples = 13000
    assert cfg.memory_plan(raw)["malvar_step"] == 3
    streamed = cfg.run(raw)
    cfg.runtime.fuse_demosaic = False
    np.testing.assert_array_equal(streamed, cfg.run(raw))
    cfg.runtime.legacy_malvar = False
    if any(mars.simd_caps().values()):
        assert not np.array_equal(streamed, cfg.run(raw))
