"""Parity with the original float pipeline, including tails and clipped pixels."""
import numpy as np
import pytest

import mars_isp as mars

GAINS = (1.73, 1., .81)
MATRIX = np.array([[1.1, -.1, 0], [0, 1, 0], [0, -.2, 1.2]], np.float32)


@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 1023)])
@pytest.mark.parametrize("out16", [False, True])
@pytest.mark.parametrize("simd", ["auto", "scalar"])
@pytest.mark.parametrize("clip", [False, True])
def test_fused_matches_float(dtype, white, out16, simd, clip):
    cfg = mars.Config()
    cfg.runtime.simd = simd
    cfg.runtime.timings = True
    cfg.isp.out16 = out16
    cfg.isp.ccm = MATRIX.tolist()
    cfg.isp.white_level = white
    cfg.isp.do_neutralize_clipped = clip
    cfg.isp.green_clip_frac = .53
    cfg.isp.shade = (23., 20., .6, 12., 32., 24., 1.1)
    cfg.isp.exposure_ev = -.25
    cfg.isp.post_steps = ()
    raw = np.random.default_rng(42).integers(white + 1, size=(65, 87), dtype=dtype)
    output = cfg.run(raw.copy())
    assert ("neutralize+finish" in cfg.timings) == clip
    cfg.runtime.fuse_color = False
    expected = cfg.run(raw.copy())
    assert ("neutralize" in cfg.timings) == clip
    np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 1023)])
def test_packed_direct(dtype, white):
    # Multiple chunks, non-contiguous source, shade origin across chunk boundaries.
    src = np.random.default_rng(1).integers(white+1, size=(519, 1042, 3), dtype=dtype)[:, ::2]
    saved = src.copy()
    lut = mars.srgb_lut(white, out16=True)
    opts = dict(white_level=white, shade=(120., 71., .5, 6., 250., 50., 1.1))
    floats = src.astype(np.float32)
    assert mars.auto_wb_lift(src, MATRIX, white) == mars.auto_wb_lift(floats, MATRIX, white)
    mars.neutralize_clipped(floats, white, GAINS, green_frac=.5)
    expected = mars.finish_still_rgb(floats, GAINS, MATRIX, .6, lut, **opts)
    result = mars.finish_still_rgb(src, GAINS, MATRIX, .6, lut, green_clip_frac=.5, **opts)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(src, saved)


@pytest.mark.parametrize("shape", [(3, 5), (21, 31), (521, 577)])
@pytest.mark.parametrize("simd", ["auto", "scalar"])
def test_dpc_u8(shape, simd):
    cfg = mars.Config()
    cfg.runtime.simd = simd
    raw = np.random.default_rng(19).integers(256, size=shape, dtype=np.uint8)
    coords = ([0, 1, 1, -2, shape[0]-1], [1, 1, 1, 2, shape[1]-1])
    dst = np.empty_like(raw)
    with cfg.active():
        expected, count = mars.correct_defect_pixels(raw, 255, coords)
        actual, changed = mars.correct_defect_pixels(raw, 255, coords, keep_u8=True, out=dst)
    assert actual is dst and count == changed
    np.testing.assert_array_equal(actual, expected)


def test_workspace_and_hook():
    cfg = mars.Config()
    cfg.runtime.timings = True
    cfg.isp.white_level = 255
    cfg.isp.do_neutralize_clipped = True
    cfg.isp.hflip = True
    ws = mars.IspWorkspace()
    raw = np.random.default_rng(5).integers(256, size=(96, 129), dtype=np.uint8)

    def hook(frame):
        assert frame.dtype == np.float32
        return frame * .9

    expected = cfg.run(raw, linear_hook=hook)
    assert "neutralize" in cfg.timings
    out = cfg.run(raw, linear_hook=hook, workspace=ws)
    assert out is ws._out and ws._raw.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)
    assert cfg.run(raw, workspace=ws) is out
    np.testing.assert_array_equal(out, cfg.run(raw))


def test_legacy_library_fallback(monkeypatch):
    from mars_isp.isp import pipeline
    from mars_isp.ops import color, raw
    for module in (color, raw):
        real = module._isp_function
        monkeypatch.setattr(module, "_isp_function", lambda name, *args, fn=real:
                            None if name in {"mars_isp_still_finish_packed_v1", "mars_isp_dpc_u8_v1",
                                             "mars_isp_auto_wb_lift_u8_v1"} else fn(name, *args))
    assert pipeline._packed_finish() is None
    image = np.random.default_rng(11).integers(256, size=(49, 53), dtype=np.uint8)
    pipe = mars.IspPipeline(do_neutralize_clipped=True)
    old = pipe.run(image, white_level=255)
    monkeypatch.undo()
    np.testing.assert_array_equal(old, pipe.run(image, white_level=255))
