import numpy as np
import pytest

import mars_isp as mars
import strip_reference as ref


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(4, 5), (53, 65), (101, 109)])
@pytest.mark.parametrize("rows", [1, 7, 37])
def test_strips(dtype, shape, rows):
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, shape, dtype=dtype)
    rgb = rng.integers(0, np.iinfo(dtype).max, (*shape, 3), dtype=dtype)
    for fn, a, options in [
        (mars.denoise_bayer, raw, dict(radius=2)),
        (mars.denoise_bayer, raw, dict(radius=5, strength=3.)),
        (mars.sharpen_y, rgb, dict(radius=1)),
        (mars.sharpen_y, rgb, dict(radius=3, threshold=.02)),
        (mars.sharpen_y, rgb, dict(radius=64, threshold=.01)),
    ]:
        expected = fn(a.copy(), **options)
        assert expected is not None
        np.testing.assert_array_equal(fn(a.copy(), tile_size=rows, **options), expected)


@pytest.mark.parametrize("radius", [1, 3, 8])
def test_numpy(radius):
    rng = np.random.default_rng(4)
    cfg = mars.Config()
    cfg.runtime.simd = "scalar"
    raw = rng.integers(0, 1024, (39, 43), dtype=np.uint16)
    actual = cfg.call("denoise_bayer", raw.copy(), radius=radius, strength=3.)
    np.testing.assert_allclose(actual, ref.denoise(raw, radius, 3.), atol=1, rtol=0)
    rgb = rng.integers(0, 65536, (37, 45, 3), dtype=np.uint16)
    for spike in (0., 6.):
        actual = mars.sharpen_y(rgb.copy(), .8, spike, radius=radius, threshold=.02)
        np.testing.assert_allclose(actual, ref.sharpen(rgb, radius, spike_thresh=spike), atol=1, rtol=0)
    np.testing.assert_array_equal(mars.sharpen_y(rgb.copy(), 1., 0., radius=radius, threshold=1.), rgb)


def test_budget():
    rng = np.random.default_rng(11)
    rgb = rng.integers(256, size=(191, 501, 3), dtype=np.uint8)
    raw = rgb[..., 0].copy()
    for fn, a in [(mars.sharpen_y, rgb), (mars.denoise_bayer, raw)]:
        expected = fn(a.copy(), radius=3)
        np.testing.assert_array_equal(fn(a.copy(), radius=3, memory_limit_mb=1), expected)
    huge = np.zeros((129, 2048, 3), dtype=np.uint8)
    with pytest.raises(MemoryError):
        mars.sharpen_y(huge, radius=64, memory_limit_mb=1)
    assert not huge.any()


def test_profile(tmp_path):
    cfg = mars.Config.from_dict(
        {"version": 1, "settings": {"isp": {"bayer_nr_strength": .8}}})
    assert cfg.isp.denoise.strength == .8
    cfg.isp.denoise.strength = 2.
    assert cfg.isp.bayer_nr_strength == 2.
    cfg.runtime.auto_threads = False
    assert cfg.runtime.threads == 1
    cfg.runtime.auto_threads = True
    assert cfg.runtime.threads == 0
    cfg.runtime.memory_limit_mb = 2
    cfg.runtime.tile_size = 13
    cfg.isp.denoise.radius = 5
    cfg.isp.sharpen.radius = 3
    cfg.isp.sharpen.threshold = .02
    cfg.enable_step("bayer_nr").enable_step("sharpen_y")
    cfg.save(tmp_path / "profile.json")
    loaded = mars.Config.load(tmp_path / "profile.json")
    raw = np.random.default_rng(42).integers(1024, size=(91, 123), dtype=np.uint16)
    output = loaded.run(raw.copy())
    pipe = mars.IspPipeline(raw_steps=("dpc", "bayer_nr"), bayer_nr_strength=2., bayer_nr_radius=5,
                            post_steps=("chroma_nr", "defringe", "sharpen_y"),
                            sharpen_radius=3, sharpen_threshold=.02)
    np.testing.assert_array_equal(output, pipe.run(raw.copy()))
    assert not np.array_equal(output, mars.Config().run(raw.copy()))
    for invalid in [0, -1, 9, True, 2.5]:
        with pytest.raises(ValueError):
            cfg.isp.denoise.radius = invalid
        with pytest.raises(ValueError):
            mars.denoise_bayer(raw, radius=invalid)
    with pytest.raises(ValueError):
        cfg.isp.sharpen.threshold = float("nan")
