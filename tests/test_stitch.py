import numpy as np
from mars_isp import stitch


def _make_strip(w: int, h: int, x_off: int = 0) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    r = ((x + x_off) * 5 + y * 3) % 256
    g = ((x + x_off) * 2 + y * 7) % 256
    b = ((x + x_off) ^ y) % 256
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def test_stitch_fixed_and_to_png(tmp_path):
    f1 = np.zeros((32, 64, 3), dtype=np.uint8)
    f2 = np.full((32, 64, 3), 200, dtype=np.uint8)
    out = stitch.stitch_fixed([f1, f2], dx=48, dy=0, curve="twoband", blend_width=6)
    assert out.shape == (32, 112, 3)

    png_path = tmp_path / "out.png"
    w, h, ch = stitch.stitch_fixed_to_png([f1, f2], str(png_path), dx=48, dy=0, curve="twoband", blend_width=6)
    assert (w, h, ch) == (112, 32, 3)
    assert png_path.exists() and png_path.stat().st_size > 0


def test_align_sad_and_stitch_sad():
    f1 = _make_strip(80, 40, x_off=0)
    f2 = _make_strip(80, 40, x_off=56)
    dx, dy, conf = stitch.align_sad(f1, f2, min_overlap_x=16, max_overlap_x=40, max_dy=4)
    assert dx == 56
    assert dy == 0
    assert conf > 0.95

    stitched, report = stitch.stitch_sad_with_report([f1, f2], min_overlap_x=16, max_overlap_x=40, max_dy=4)
    assert stitched.shape == (40, 136, 3)
    assert len(report) == 1
    assert report[0][0] == 56


def test_stitch_placed_and_sectors():
    f1 = _make_strip(40, 30, x_off=0)
    f2 = _make_strip(40, 30, x_off=20)
    placed = stitch.stitch_placed([f1, f2], [(0, 0), (20, 0)], curve="cosine", blend_width=8)
    assert placed.shape == (30, 60, 3)

    top = np.random.default_rng(42).random((60, 40), dtype=np.float32)
    bot = top.copy()
    shifts, nccs = stitch.align_vertical_sectors(top, bot, sectors=2, start_row=0, end_row=20)
    assert len(shifts) == 2
    assert len(nccs) == 2


def test_stitch_vertical_seam():
    top = np.full((40, 32, 3), 100, dtype=np.uint8)
    bot = np.full((40, 32, 3), 100, dtype=np.uint8)
    top[30, :, :] = 250
    out = stitch.stitch_vertical_seam(top, bot, dy=20, feather_radius=2, gain_match=False)
    assert out.shape == (60, 32, 3)
    assert out[30, 16, 0] < 150


def test_align_and_stitch_halves():
    y, x = np.mgrid[0:120, 0:60]
    full = np.stack([(x * 5 + y * 3) % 256, (x * 2 + y * 7) % 256, (x ^ y) % 256], axis=-1).astype(np.uint8)
    top = np.ascontiguousarray(full[:80])
    bot_raw = stitch.flip_180(full[40:])

    dy, dx, conf = stitch.align_halves(top, bot_raw, rotate_bottom_180=True, min_overlap=20, max_overlap=60, max_drift_x=5)
    assert dy == 40
    assert dx == 0
    assert conf > 0.95

    out, (s_dy, s_dx) = stitch.stitch_halves(
        top, bot_raw, rotate_bottom_180=True, min_overlap=20, max_overlap=60, max_drift_x=5
    )
    assert s_dy == 40
    assert s_dx == 0
    assert out.shape == (120, 60, 3)


def test_stitch_halves_with_report():
    rng = np.random.default_rng(123)
    full = rng.integers(30, 220, (240, 120, 3), dtype=np.uint8)
    top = full[:150]
    bot = stitch.flip_180(full[90:])
    out, report = stitch.stitch_halves_with_report(
        top, bot, rotate_bottom_180=True, min_overlap=40, auto_rotate=False,
    )
    assert out.shape[1] == 120 and out.shape[0] >= 220
    assert report["method"] in ("dp_seam", "fixed")
    assert report["confidence"] > 0.8
    assert isinstance(report["tilt_deg"], float)
