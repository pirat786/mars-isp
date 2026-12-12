"""RAW exposure control has no camera side effects."""
import numpy as np
import pytest

import mars_isp as mars


@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 1023),
                                         (np.uint16, 4095), (np.uint16, 16383)])
def test_metering(dtype, white):
    data = np.random.default_rng(42).integers(white + 1, size=(43, 74), dtype=dtype)
    raw = data[:, ::2]
    saved = raw.copy()
    result = mars.recommend_exposure(raw, 1000, white_level=white, roi=(4, 3, 32, 40),
                                     max_clipped=1, max_step_ev=2)
    mean = raw[3:, 4:36].mean() / white
    assert result["brightness"] == pytest.approx(mean)
    assert result["clipped_fraction"] == pytest.approx(np.mean(raw >= white * 0.98))
    assert result["next_us"] == pytest.approx(1000 * 0.35 / mean)
    np.testing.assert_array_equal(raw, saved)


def test_dark_roi_protects_highlights_outside():
    raw = np.zeros((10, 10), dtype=np.uint8)
    raw[0] = 255
    info = mars.recommend_exposure(raw, 1000, roi=(0, 1, 10, 9))
    assert info["brightness"] == 0
    assert info["clipped_fraction"] == 0.1
    assert info["delta_ev"] == pytest.approx(-0.25)
    assert info["next_us"] == pytest.approx(1000 * 2**-0.25)
    assert mars.recommend_exposure(raw, 1000, min_us=999)["next_us"] == 999


def test_frame_sequence():
    exposure = 100
    for _ in range(20):
        raw = np.full((7, 9), round(exposure / 10), dtype=np.uint16)
        info = mars.recommend_exposure(raw, exposure, white_level=1000, target=0.2)
        assert abs(info["delta_ev"]) <= 0.25000001
        exposure = info["next_us"]
    assert exposure == pytest.approx(2000, rel=0.005)


@pytest.mark.parametrize("options", [
    dict(roi=(0, 0, 0, 3)), dict(roi=(1, 0, 5, 1)), dict(roi=(-1, 1, 1, 1)),
    dict(roi=(1, 2, 3)), dict(min_us=1100), dict(max_us=10), dict(white_level=256),
    dict(target=0), dict(max_clipped=-1), dict(max_step_ev=17), dict(clip_frac=float("nan")),
])
def test_bad_options(options):
    with pytest.raises(ValueError):
        mars.recommend_exposure(np.zeros((5, 5), np.uint8), 1000, **options)
