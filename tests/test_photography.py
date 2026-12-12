"""Independent checks for the P5 photography operations."""
import numpy as np
import pytest

import mars_isp as mars


def test_temperature_profile_to_dark():
    cold = np.full((33, 41), 10, np.uint16)
    warm = np.full_like(cold, 30)
    hot = np.full_like(cold, 70)
    table = [(45, hot), (5, cold), (25, warm)]
    out = np.empty(cold.shape, np.float32)
    for t, expected in ((-10, 10), (15, 20), (25, 30), (30, 40), (60, 70)):
        assert mars.temperature_profile(table, t, out=out) is out
        np.testing.assert_array_equal(out, expected)
    dark = mars.temperature_profile(table, 30)
    np.testing.assert_array_equal(mars.calibrate_raw(hot, dark=dark), 30)
    with pytest.raises(ValueError):
        mars.temperature_profile([(0, cold), (0, hot)], 0)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_shift_and_scale(dtype):
    y, x = np.indices((19, 23))
    raw = np.stack((x * 4, y, y * 4), axis=2).astype(dtype)
    corrected = mars.correct_chromatic(raw, red=(0.5, 0, 1), blue=(0, -0.5, 1))
    np.testing.assert_array_equal(corrected[..., 0], np.minimum(4*x + 2, 88))
    np.testing.assert_array_equal(corrected[..., 1], y)
    np.testing.assert_array_equal(corrected[..., 2], np.maximum(4*y - 2, 0))
    scaled = mars.correct_chromatic(raw, red=(0, 0, 0.5), center=(0, 0))
    np.testing.assert_array_equal(scaled[..., 0], 2*x)
    np.testing.assert_array_equal(mars.correct_chromatic(raw), raw)


def test_ccm_fit_and_config():
    rng = np.random.default_rng(42)
    measured = rng.uniform(0.01, 0.6, (24, 3))
    known = np.array([[1.1, -.1, 0], [.05, .9, .05], [0, -.2, 1.2]])
    target = measured @ known.T + rng.normal(0, .001, measured.shape)
    matrix = mars.fit_ccm(measured, target)
    expected = np.linalg.lstsq(measured, target, rcond=None)[0].T
    np.testing.assert_allclose(np.reshape(matrix, (3, 3)), expected, atol=1e-12)
    cfg = mars.Config()
    cfg.isp.ccm = matrix
    cfg.validate()
    for bad in (np.ones_like(measured), measured[:2], np.full_like(measured, np.nan)):
        with pytest.raises(ValueError):
            mars.fit_ccm(bad, target[:len(bad)])


def test_hdr_recovers_highlights_shadows_and_rejects_motion():
    scene = np.array([[.02, .25, 1.5, 2.5]], np.float32)
    times = [.25, 1, 4]
    frames = [np.minimum(scene * t, 1) for t in times]
    frames[0][0, 1] = .8
    frames[2][0, 1] = .1
    result = mars.merge_hdr(frames, times)
    np.testing.assert_allclose(result, scene, atol=1e-6)
    fused = mars.exposure_fusion(frames, times)
    assert 0.02 < fused[0, 0] <= .08
    assert fused[0, 1] == .25
    np.testing.assert_allclose(fused[0, 2:], scene[0, 2:] / 4)
    np.testing.assert_array_equal(mars.merge_hdr([frames[1]]*2, [1, 1]), frames[1])


@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 4095), (np.float32, 1)])
def test_rgb_bracket_reference(dtype, white):
    rng = np.random.default_rng(42)
    frames = [(rng.random((177, 251, 3))*white).astype(dtype) for _ in range(3)]
    frames[0][0, 0] = 0
    frames[1][0, 0] = frames[2][0, 0] = white
    exposures = np.array([1., 2., 4.])
    a = np.stack(frames).astype(float) / white
    weights = a.max(axis=-1, keepdims=True)
    weights *= 1 - weights
    for op, scale in [(mars.merge_hdr, 2 / exposures), (mars.exposure_fusion, np.ones(3))]:
        numerator = (a * weights * scale[:, None, None, None]).sum(axis=0)
        denom = weights.sum(axis=0)
        expected = np.divide(numerator, denom, out=a[1].copy(), where=denom > 0)
        out = np.empty_like(frames[0], dtype=np.float32)
        assert op(frames, exposures, white_level=white, motion=1, out=out) is out
        np.testing.assert_allclose(out, expected, atol=2e-7)


def test_temporal_raw_moving_edge():
    a = np.array([[10, 207, 1000]], np.uint16)
    b = np.array([[12, 208, 1003]], np.uint16)
    c = np.array([[14, 30, 1002]], np.uint16)
    np.testing.assert_array_equal(mars.temporal_raw([a, b, c], threshold=5), [[12, 30, 1002]])
    np.testing.assert_array_equal(mars.temporal_raw([a, b, c], reference=0, threshold=0), a)


def test_local_tone_reference():
    rgb = np.random.default_rng(42).random((17, 25, 3), dtype=np.float32) * 3
    rgb[0, 0] = 0
    luma = np.minimum(rgb @ [.2126, .7152, .0722], 1)
    kernel = np.exp(-0.5 * np.arange(-3, 4)**2)
    kernel /= kernel.sum()
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(luma, 3, mode="symmetric"), (7, 7))
    base = np.einsum("xyij,i,j->xy", windows, kernel, kernel)
    lift = 1 + .6 / (1 + 8 * base)
    expected = rgb * (lift / (1 + lift * rgb.max(axis=2)))[..., None]
    actual = mars.local_tone_map(rgb, sigma=1, shadows=.6)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    assert np.all((0 <= actual) & (actual <= 1))


def test_invalid_inputs_and_aliases():
    a = np.ones((3, 3), np.float32)
    rgb = np.ones((3, 3, 3), np.float32)
    for call in (lambda: mars.merge_hdr([a, a], [1, 0]),
                 lambda: mars.merge_hdr([a, a], [1, 1], out=a),
                 lambda: mars.merge_hdr([rgb, a], [1, 2]),
                 lambda: mars.exposure_fusion([a, a], [1, 2], reference=3),
                 lambda: mars.temporal_raw([a, a]),
                 lambda: mars.local_tone_map(rgb, sigma=-1),
                 lambda: mars.local_tone_map(-rgb),
                 lambda: mars.correct_chromatic(rgb, red=(0, 0, 0)),
                 lambda: mars.temperature_profile([(10, a)], 10, out=a)):
        with pytest.raises(ValueError):
            call()
