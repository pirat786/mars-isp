"""Streaming, buffer accounting, worker limits and per-stage parity."""
import numpy as np
import pytest

import mars_isp as mars
from mars_isp.ops import color


@pytest.mark.parametrize("pattern", ["RGGB", "GRBG", "GBRG", "BGGR"])
@pytest.mark.parametrize("simd", ["auto", "scalar"])
@pytest.mark.parametrize("clip,out16", [(False, False), (True, True)])
def test_streaming_matches_full(pattern, simd, clip, out16):
    cfg = mars.Config()
    cfg.runtime.simd = simd
    cfg.runtime.timings = True
    cfg.runtime.threads = 3
    cfg.isp.pattern = pattern
    cfg.isp.awb.target_samples = 13000
    cfg.isp.out16 = out16
    cfg.isp.do_neutralize_clipped = clip
    cfg.isp.green_clip_frac = .52
    cfg.isp.shade = (95., 81., .5, 41., 140., 95., 1.23)
    cfg.isp.exposure_ev = -.25
    raw = np.random.default_rng(42).integers(1024, size=(361, 874), dtype=np.uint16)[:, ::2]
    assert cfg.memory_plan(raw)["malvar_step"] == 3
    actual = cfg.run(raw)
    assert "malvar_grid" in cfg.timings
    cfg.runtime.fuse_demosaic = cfg.runtime.inplace_post = False
    expected = cfg.run(raw)
    assert "demosaic" in cfg.timings
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(17, 7), (513, 257), (777, 415), (1025, 521)])
@pytest.mark.parametrize("strength", [1, 4, 7])
def test_inplace_boundaries(shape, strength):
    rgb = np.random.default_rng(11).integers(256, size=(*shape, 3), dtype=np.uint8)
    cfg = mars.Config()
    cfg.runtime.threads = 3
    with cfg.active():
        expected = color.denoise_chroma_defringe(rgb, chroma_strength=strength)
        actual = color.denoise_chroma_defringe(rgb, chroma_strength=strength, inplace=True)
    assert actual is rgb
    np.testing.assert_array_equal(actual, expected)


def test_too_small_fails_before_writes():
    raw = np.full((800, 1200), 500, dtype=np.uint16)
    cfg = mars.Config()
    cfg.isp.raw_steps = ("black_level", "dpc")
    cfg.isp.black_level_pct = 1
    cfg.runtime.memory_limit_mb = 1
    plan = cfg.memory_plan(raw)
    assert not plan["fits"] and plan["peak_bytes"] == max(plan["stages"].values())
    with pytest.raises(MemoryError, match=plan["peak_stage"]):
        cfg.run(raw)
    assert np.all(raw == 500)


def test_thread_and_tile_limits_restore_on_error(monkeypatch):
    cfg = mars.Config()
    cfg.runtime.threads = 8
    cfg.isp.sharpen.enabled = True
    raw = np.random.default_rng(42).integers(1024, size=(600, 900), dtype=np.uint16)
    baseline = cfg.run(raw)
    cfg.runtime.memory_limit_mb = 4
    plan = cfg.memory_plan(raw)
    assert plan["fits"] and plan["peak_bytes"] <= 4 * 1024**2
    assert 0 < plan["tile_size"] < len(raw) and 0 < plan["threads"] < 8
    before = mars.get_num_threads()
    np.testing.assert_array_equal(cfg.run(raw), baseline)
    assert mars.get_num_threads() == before

    def stop(*args, **kwargs):
        assert mars.get_num_threads() == plan["threads"]
        raise RuntimeError("interrupt")

    monkeypatch.setattr(mars.ops, "sharpen_y", stop)
    with cfg.active():
        with pytest.raises(RuntimeError, match="interrupt"):
            cfg.run(raw)
        assert mars.get_num_threads() == 8
    assert mars.get_num_threads() == before


def test_reuse_after_switch_and_hooks():
    cfg = mars.Config()
    cfg.runtime.threads = 4
    cfg.runtime.reuse_buffers = True
    cfg.runtime.memory_limit_mb = 32
    cfg.runtime.timings = True
    raw = np.full((720, 1280), 350, dtype=np.uint16)
    streamed = cfg.run(raw).copy()
    assert cfg._workspace._demosaic is None and cfg._workspace._post is None
    original = cfg.run(raw, linear_hook=lambda x: x)
    np.testing.assert_array_equal(original, streamed)
    assert cfg._workspace._demosaic is not None
    assert cfg._workspace._post is None
    np.testing.assert_array_equal(cfg.run(raw), streamed)
    assert cfg._workspace._demosaic is None
    source = np.full((*raw.shape, 3), 100, dtype=np.uint8)
    out = cfg.run(raw, post_hook=lambda _: source)
    assert not np.shares_memory(source, out)


@pytest.mark.parametrize("method", ["ea", "rcd", "ahd", "malvar5x5"])
def test_mode_estimates(method):
    raw = np.zeros((481, 721), dtype=np.uint16)
    pipe = mars.IspPipeline(demosaic=method, memory_limit_mb=1)
    plan = pipe.memory_plan(raw)
    assert not plan["fits"]
    with pytest.raises(MemoryError):
        pipe.run(raw)
    assert (plan["malvar_step"] > 0) == (method == "malvar5x5")


def test_previous_library_and_disabled_fusion(monkeypatch):
    cfg = mars.Config()
    raw = np.random.default_rng(42).integers(1024, size=(361, 475), dtype=np.uint16)
    cfg.isp.awb.target_samples = 13000
    expected = cfg.run(raw)
    original = color._isp_function

    def legacy(symbol, *args, **kwargs):
        if symbol in {"mars_isp_malvar_grid_u16_v1", "mars_isp_malvar_finish_u16_v1",
                      "mars_isp_chroma_defringe_inplace_v1"}:
            return None
        return original(symbol, *args, **kwargs)

    monkeypatch.setattr(color, "_isp_function", legacy)
    assert cfg.memory_plan(raw)["malvar_step"] == 0
    np.testing.assert_array_equal(cfg.run(raw), expected)


def test_4k_budget_selection_and_reset():
    raw = np.zeros((2160, 3840), dtype=np.uint16)
    cfg = mars.Config()
    cfg.runtime.threads = 8
    cfg.runtime.memory_limit_mb = 40
    cfg.isp.sharpen.enabled = True
    plan = cfg.memory_plan(raw)
    assert plan["fits"] and 0 < plan["tile_size"] < raw.shape[0]
    assert plan["peak_bytes"] <= 40 * 1024**2
    assert cfg.runtime.tile_size == 0 and cfg.runtime.threads == 8
    cfg.runtime.memory_limit_mb = 36
    assert not cfg.memory_plan(raw)["fits"]
    cfg.reset()
    assert cfg.memory_plan(raw)["limit_bytes"] == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (25, 1), (512, 730), (513, 731)])
@pytest.mark.parametrize("h,v", [(True, False), (False, True), (True, True)])
def test_owned_flip(dtype, shape, h, v):
    frame = np.arange(np.prod(shape) * 3, dtype=dtype).reshape(*shape, 3)
    expected = frame[::-1 if v else 1, ::-1 if h else 1].copy()
    cfg = mars.Config()
    cfg.runtime.threads = 3
    with cfg.active():
        assert color._flip_owned(frame, h, v) is frame
    np.testing.assert_array_equal(frame, expected)


@pytest.mark.parametrize("raw_only,out16", [(False, False), (True, False), (True, True)])
def test_flip_reuses_one_output(raw_only, out16):
    raw = np.random.default_rng(42).integers(1024, size=(361, 437), dtype=np.uint16)
    cfg = mars.Config()
    cfg.runtime.reuse_buffers = True
    cfg.runtime.memory_limit_mb = 64
    cfg.isp.hflip = cfg.isp.vflip = True
    kw = dict(raw_only=raw_only, out16=out16)
    plan = cfg.memory_plan(raw, **kw)
    first = cfg.run(raw, **kw)
    assert first is cfg._workspace._out and cfg._workspace._post is None
    original = first.copy()
    assert cfg.run(raw, **kw) is first
    np.testing.assert_array_equal(first, original)
    cfg.runtime.inplace_post = False
    separate = cfg.memory_plan(raw, **kw)
    assert separate["stages"]["output"] - plan["stages"]["output"] == first.nbytes
    np.testing.assert_array_equal(cfg.run(raw, **kw), original)


def test_flip_preserves_hook_buffer_and_supports_old_library(monkeypatch):
    from mars_isp.isp import _memory
    cfg = mars.Config()
    cfg.isp.hflip = True
    raw = np.arange(39 * 57, dtype=np.uint16).reshape(39, 57) % 1024
    src = np.arange(raw.size * 3, dtype=np.uint8).reshape(*raw.shape, 3)
    original = src.copy()
    result = cfg.run(raw, post_steps=("flip",), post_hook=lambda _: src)
    np.testing.assert_array_equal(result, original[:, ::-1])
    np.testing.assert_array_equal(src, original)
    cfg.runtime.reuse_buffers = True
    expected = cfg.run(raw, post_steps=("flip",)).copy()
    monkeypatch.setattr(_memory, "_inplace_flip", lambda: None)
    actual = cfg.run(raw, post_steps=("flip",))
    assert actual is cfg._workspace._post
    np.testing.assert_array_equal(actual, expected)


def test_workspace_reset_and_accounting():
    cfg = mars.Config()
    cfg.runtime.reuse_buffers = True
    cfg.runtime.memory_limit_mb = 32
    cfg.runtime.fuse_demosaic = cfg.runtime.inplace_post = False
    ws = cfg.workspace
    raw = np.full((145, 231), 271, dtype=np.uint16)
    out = cfg.run(raw)
    assert ws.buffer_bytes() == dict(raw=raw.nbytes, demosaic=3 * raw.nbytes,
                                     out=out.nbytes, post=out.nbytes)
    ws.reset()
    assert not any(ws.buffer_bytes().values())
    fresh = cfg.run(raw)
    assert not np.shares_memory(fresh, out)
    np.testing.assert_array_equal(fresh, out)


def test_workspace_rejects_overlapping_frames_and_releases_after_error():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    ws = mars.IspWorkspace()
    raw = np.full((37, 61), 214, dtype=np.uint16)
    entered, leave = Event(), Event()

    def hold(image):
        with pytest.raises(RuntimeError, match="already in use"):
            ws.reset()
        entered.set()
        if not leave.wait(10):
            raise TimeoutError("Test did not release frame")
        raise ValueError("hook failure")

    normal = mars.IspPipeline()
    blocked = mars.IspPipeline(post_hook=hold)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(blocked.run, raw, workspace=ws)
        try:
            assert entered.wait(10)
            for op in (ws.reset, ws.buffer_bytes, lambda: ws.get_raw(raw.shape, raw.dtype),
                       lambda: normal.run(raw, workspace=ws)):
                with pytest.raises(RuntimeError, match="already in use"):
                    op()
            expected = normal.run(raw, workspace=mars.IspWorkspace())
        finally:
            leave.set()
        with pytest.raises(ValueError, match="hook failure"):
            future.result(timeout=10)
    np.testing.assert_array_equal(normal.run(raw, workspace=ws), expected)
    ws.reset()
