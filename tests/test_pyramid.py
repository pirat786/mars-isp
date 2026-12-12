"""End-to-end tests for forward strip registration and drift correction."""
import numpy as np
import pytest
from mars_isp import stitch


def texture():
    return np.random.default_rng(42).integers(0, 256, (180, 1100, 3), dtype=np.uint8)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("fallback", ["sad", "zncc"])
def test_render_and_fallback(vertical, fallback):
    a = texture()[:160, :640]
    if vertical:
        a = a.swapaxes(0, 1)
    frames = [a[x:x+256] if vertical else a[:, x:x+256] for x in range(0, 385, 96)]
    out, rows = stitch.stitch_pyramid_with_report(
        frames, axis="vertical" if vertical else "horizontal",
        phase_threshold=1, fallback=fallback, curve="cosine")
    np.testing.assert_array_equal(out, a)
    assert rows[0]["method"] == "origin"
    for i, r in enumerate(rows[1:], 1):
        assert r["method"] == fallback
        assert r["levels"] == 2
        assert r["confidence"] == pytest.approx(1)
        assert r["linked"] == (i >= 2)
        assert (r["x"], r["y"]) == ((0, i*96) if vertical else (i*96, 0))


def test_long_step_and_real_transverse_motion():
    a = texture()[..., 0]
    seq = [a[10-i:138-i, i*163:i*163+256] for i in range(5)]
    rows = stitch.align_pyramid(seq, min_overlap=80)
    for i, row in enumerate(rows):
        assert (row["x"], row["y"]) == (i*163, -i)
        assert not row["linked"]


def test_phase_and_no_correction():
    a = texture()
    frames = [a[:, x:x+256] for x in (0, 32, 64)]
    rows = stitch.align_pyramid(frames, max_drift=0, correct_drift=False)
    assert rows[-1]["method"] == "phase"
    assert not rows[-1]["linked"]
    assert rows[-1]["x"] == 64


def test_ambiguous_or_invalid():
    rng = np.random.default_rng(4)
    for a in [np.ones((128, 256), "B"), np.tile(rng.integers(0, 255, (8, 8), "B"), (16, 32))]:
        with pytest.raises(ValueError, match="frame 1"):
            stitch.align_pyramid([a, a])
    a = texture()[:80, :80]
    for options in (dict(axis="x"), dict(min_overlap=0), dict(fallback="foo"),
                    dict(phase_threshold=np.nan), dict(max_drift=41), dict(min_confidence=2)):
        with pytest.raises(ValueError):
            stitch.align_pyramid([a, a], **options)
    for frames in ([], [a, a[:-1]], [a.astype("f")], [a, texture()[50:130, 100:180]]):
        with pytest.raises(ValueError):
            stitch.align_pyramid(frames)


@pytest.mark.parametrize("vertical", [False, True])
def test_exposed_borders(vertical):
    src = texture()
    frames = [src[i*3:i*3+100, i*42:i*42+160] for i in range(4)]
    if vertical:
        frames = [a.swapaxes(0, 1) for a in frames]
    image, _ = stitch.stitch_pyramid_with_report(
        frames, axis="vertical" if vertical else "horizontal")
    if vertical:
        image = image.swapaxes(0, 1)
    for i in range(4):
        y, x = i*3, i*42
        np.testing.assert_array_equal(image[y:y+100, x:x+160], src[y:y+100, x:x+160])
