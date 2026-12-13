import numpy as np
import pytest
import mars_isp as mars

pytestmark = pytest.mark.skipif(not mars.available(), reason="native library required")


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("curve", ["multiband", "twoband", "linear", "cosine", "hard", "overwrite"])
def test_stream_matches_series(tmp_path, vertical, curve):
    frames = np.random.default_rng(42).integers(0, 205, (4, 33, 33, 3), dtype=np.uint8)
    frames[1] //= 2
    settings = dict(axis="vertical" if vertical else "horizontal", curve=curve,
                    gain_match=True, gain_mode="rgb", blend_width=3, low_band_width=6)
    expected = mars.stitch.stitch_fixed(list(frames), 0 if vertical else 17,
                                        17 if vertical else 0, **settings)
    def camera():
        buf = np.empty_like(frames[0])
        for i in [1, 0, 3, 2, 1]:
            buf[:] = frames[i]
            yield i * 17, buf

    out = tmp_path / "strip.raw"
    info = mars.stitch.stitch_stream(camera(), out, length=84, reorder=1, late="drop", **settings)
    assert info == dict(width=expected.shape[1], height=expected.shape[0], frames=4, dropped=1, channels=3)
    assert out.read_bytes() == expected.tobytes()


def test_abort_preserves_output(tmp_path):
    out = tmp_path / "old.png"
    out.write_bytes(b"old")
    f = np.zeros((8, 8), np.uint8)
    for frames in [[], [(0, f)], [(1, f)], [(0, f), (0, f)], [(0, f), (4, f[:4])],
                   [(0, f), (4, f), (2, f)], [(0, f), (5, f)]]:
        with pytest.raises(ValueError):
            mars.stitch.stitch_stream(frames, out, length=12)

    def broken():
        yield 0, f
        raise RuntimeError("camera disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        mars.stitch.stitch_stream(broken(), out, length=8)
    assert out.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [out]


def test_multiband_preserves_identical_overlap(tmp_path):
    src = np.random.default_rng(12).integers(0, 256, (16, 96), dtype=np.uint8)
    out = tmp_path / "stream.raw"
    cfg = mars.Config()
    cfg.stitch.curve = "multiband"
    cfg.configure("stitch.stitch_stream", length=96)
    cfg.stitch_stream([(0, src[:, :64]), (32, src[:, 32:])], out)
    assert out.read_bytes() == src.tobytes()


def test_queue_bounds_and_gap(tmp_path):
    out = tmp_path / "strip.raw"
    frame = np.ones((5, 5), np.uint8)

    def source():
        yield 0, frame
        yield 0, frame
        yield 2, frame
        pytest.fail("read past lookahead after duplicate")

    with pytest.raises(ValueError, match="duplicate"):
        mars.stitch.stitch_stream(source(), out, length=7, reorder=1)
    with pytest.raises(ValueError, match="gaps"):
        mars.stitch.stitch_stream([(0, frame), (6, frame)], out, length=11)
    assert not out.exists()
