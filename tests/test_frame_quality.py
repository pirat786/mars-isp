"""Quality screening keeps source indices and never modifies the input."""
import numpy as np
import pytest

import mars_isp as mars
from mars_isp import stitch


def texture():
    return np.random.default_rng(42).integers(10, 230, (128, 300), dtype=np.uint8)


def test_metrics_and_cutoffs():
    a = texture()[:, ::-1]
    row = stitch.frame_quality([a])[0]
    assert row["accepted"] and row["reference"] is None and row["mae"] is None
    assert row["focus"] == pytest.approx(mars.focus_score(a))
    stats = mars.frame_stats(a, step=1)
    assert row["mean"] == stats["mean"]
    assert row["clipped_pct"] == stats["clipped_pct"]
    x = np.full((12, 12), 100, "B")
    x[1:3, 1:-1] = 250
    x[3:7, 1:-1] = 5
    info = stitch.frame_quality([x], max_clipped_pct=19, max_dark_pct=39)[0]
    assert info["clipped_pct"] == 20
    assert info["dark_pct"] == 40
    assert info["reasons"] == ["overexposed", "underexposed"]
    assert stitch.frame_quality([x], max_clipped_pct=20, max_dark_pct=40)[0]["accepted"]


def test_relative_motion_blur():
    a = texture()
    b = np.mean([np.roll(a, i, 1) for i in range(15)], axis=0).astype("B")
    frames = [a, b, np.roll(a, 2, 1)]
    row = stitch.frame_quality(frames)[1]
    assert 20 < row["focus"] < row["focus_threshold"]
    assert row["reasons"] == ["low_focus"]
    assert stitch.frame_quality(frames, min_focus_ratio=0)[1]["accepted"]


def test_history_and_color():
    a = texture()
    b = np.roll(a, 2, axis=1)
    bad = np.zeros_like(a)
    report = stitch.frame_quality([a, b, bad, a, b+1], lookback=2, duplicate_mae=1)
    assert report[2]["reasons"] == ["low_focus", "underexposed"]
    assert report[3]["reference"] == 0 and report[3]["reasons"] == ["duplicate"]
    assert report[4]["reference"] == 1 and report[4]["mae"] == 1
    assert report[4]["reasons"] == ["duplicate"]
    assert stitch.frame_quality([a, a], lookback=0)[1]["accepted"]
    assert stitch.frame_quality([a, b, a])[2]["accepted"]
    rgba = np.repeat(a[..., None], 4, axis=-1)
    alpha = rgba.copy()
    alpha[..., 3] = 0
    assert stitch.frame_quality([rgba, alpha])[1]["reasons"] == ["duplicate"]
    color = rgba.copy()
    color[..., 0] += 1
    report = stitch.frame_quality([rgba, color])
    assert report[1]["accepted"] and report[1]["mae"] == pytest.approx(1/3)


def test_screen_and_stitch():
    a = texture()
    before = a.copy()
    frames = [a[:, :160], np.zeros((128, 160), "B"), a[:, :160], a[:, 70:230]]
    image, rows = stitch.stitch_pyramid_with_report(frames, quality="filter")
    np.testing.assert_array_equal(image, a[:, :230])
    np.testing.assert_array_equal(a, before)
    assert [r["source_index"] for r in rows] == list(range(4))
    assert [r["skipped"] for r in rows] == [False, True, True, False]
    assert "x" not in rows[1] and rows[3]["x"] == 70
    pair = [frames[0], frames[-1]]
    image, rows = stitch.stitch_pyramid_with_report(pair, quality="report",
                                                     quality_options={"min_focus": 1e8})
    assert all(not r["skipped"] and not r["quality"]["accepted"] for r in rows)
    baseline, old = stitch.stitch_pyramid_with_report(pair)
    np.testing.assert_array_equal(image, baseline)
    assert "quality" not in old[0]
    with pytest.raises(stitch.FrameQualityError) as err:
        stitch.stitch_pyramid_with_report(frames, quality="report")
    assert len(err.value.report) == 4 and not err.value.report[1]["skipped"]
    with pytest.raises(stitch.FrameQualityError) as err:
        stitch.stitch_pyramid_with_report([frames[1]], quality="filter")
    assert err.value.report[0]["skipped"]


def test_validation():
    a = texture()
    for frames in ([], [a, a[:-1]], [a.astype("f")], [a[:2]], [a.astype("uint16")]):
        with pytest.raises(ValueError):
            stitch.frame_quality(frames)
    for kwargs in (dict(lookback=-1), dict(min_mean=241), dict(min_focus=np.nan),
                   dict(max_dark_pct=101), dict(min_focus_ratio=2), dict(duplicate_mae=-1)):
        with pytest.raises(ValueError):
            stitch.frame_quality([a], **kwargs)
    with pytest.raises(ValueError):
        stitch.stitch_pyramid_with_report([a], quality="unknown")
