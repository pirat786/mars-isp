"""Independent geometry and seam checks on synthetic uint8 frames."""
import numpy as np
import pytest
import mars_isp as mars
from mars_isp import stitch


def texture():
    return np.random.default_rng(42).integers(0, 255, (256, 600), dtype=np.uint8)


@pytest.mark.parametrize("angle", [-2., -.75, 0., 1.25, 2.5])
def test_correct_tilt(angle):
    a = texture()[:, :256]
    b = mars.rotate(a, angle)
    corrected, info = stitch.correct_tilt(a, b)
    assert info["angle_deg"] == pytest.approx(angle, abs=.09)
    assert info["mad_deg"] < .2
    if angle:
        assert mars.mse(a, corrected) < mars.mse(a, b)
    else:
        np.testing.assert_array_equal(corrected, a)


def test_partial_overlap():
    a = texture()
    part = mars.rotate(a[96:, 12:332], -1.2)
    assert stitch.estimate_halves_tilt(a[:196, :320], part, 96, 12) == pytest.approx(-1.2, abs=.1)
    assert stitch.estimate_halves_tilt(a, part, 254, 0) == 0


def test_pyramid_rotation():
    a = texture()
    frames = [a[:, :256], mars.rotate(a[:, 64:320], 1.25), mars.rotate(a[:, 128:384], -1.25)]
    out, rows = stitch.stitch_pyramid_with_report(frames, correct_rotation=True)
    assert [r["tilt_deg"] for r in rows] == pytest.approx([0, 1.25, -1.25], abs=.1)
    assert [r["x"] for r in rows] == pytest.approx([0, 64, 128], abs=.2)
    assert out.shape == (256, 384)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("drift", [0, 3, -4])
@pytest.mark.parametrize("c", [1, 3, 4])
def test_ring(axis, drift, c):
    a = texture()[:120, :256]
    if c > 1:
        a = np.repeat(a[..., None], c, axis=2)
    strip = np.concatenate((a, np.roll(a[:, :37], drift, axis=0)), axis=1)
    if axis == "vertical":
        strip = strip.swapaxes(0, 1)
    result, info = stitch.close_panorama(strip, min_overlap=20, max_overlap=48, axis=axis)
    if axis == "vertical":
        result = result.swapaxes(0, 1)
    assert info == pytest.approx(dict(overlap=37, drift=drift, confidence=1))
    assert result.shape[:2] == (120-abs(drift), 256)
    if drift == 0:
        np.testing.assert_array_equal(result, a)
    start = max(0, -drift)
    np.testing.assert_array_equal(result[:, :37], a[start:start+len(result), :37])


def test_ambiguous():
    a = np.full((64, 128), 25, "B")
    with pytest.raises(ValueError):
        stitch.estimate_rotation(a, a)
    periodic = np.tile(texture()[:64, :8], (1, 16))
    for src in (a, periodic, texture(), a.astype("f")):
        with pytest.raises(ValueError):
            stitch.close_panorama(src, min_overlap=12, max_overlap=32)
    for kwargs in (dict(max_drift=33), dict(min_confidence=-1), dict(axis="bad")):
        with pytest.raises(ValueError):
            stitch.close_panorama(a, min_overlap=16, max_overlap=24, **kwargs)
