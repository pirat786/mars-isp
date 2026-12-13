import numpy as np
import pytest
import mars_isp as m


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_points(dtype):
    top = np.iinfo(dtype).max
    src = np.random.default_rng(42).integers(0, top, (257, 513, 3), dtype=dtype)[:, ::-1]
    expected = np.maximum(0, src.astype("f")-[1, 2, 3])*[.5, 1, 2]
    buf = np.empty(src.shape, dtype=dtype)
    assert m.black_gain(src, [1, 2, 3], [.5, 1, 2], out=buf) is buf
    np.testing.assert_array_equal(buf, np.minimum(top, np.floor(expected+.5)))
    mask, n = m.threshold_count(src, 101, out=buf)
    assert mask is buf and n == np.count_nonzero(src > 101)
    np.testing.assert_array_equal(mask, np.where(src > 101, top, 0))
    with pytest.raises(ValueError):
        m.black_gain(buf, out=buf)
    with pytest.raises(ValueError):
        m.threshold_count(src, np.nan)
    with pytest.raises(ValueError):
        m.black_gain(src, gain=[1, 2])


@pytest.mark.parametrize("wh", [(1, 1), (12, 8), (3, 5)])
def test_resize_normalize(wh):
    w, h = wh
    src = np.arange(60, dtype=np.uint16).reshape(4, 5, 3)
    y, x = np.indices((h, w))
    u, v = np.clip((x+.5)*5/w-.5, 0, 4), np.clip((y+.5)*4/h-.5, 0, 3)
    expected = (15*v + 3*u)[..., None] + [2, 1, 0]
    cfg = m.Config()
    cfg.configure("resize_normalize", swap_rb=True, scale=[1, .2, .5], bias=-.5)
    result = cfg.call("resize_normalize", src, w, h)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected*[1, .2, .5]-.5, atol=1e-5)


def test_composed_maps():
    y, x = np.indices((6, 8), dtype="f")
    planes = m.compose_maps(3, 2, [("crop", 1.5, 1), ("remap", 2*x, y+1),
                                  ("matrix", [1,0,1, 0,1,-1, 0,0,1])])
    np.testing.assert_array_equal(planes[0], [[4, 6, 8]]*2)
    np.testing.assert_array_equal(planes[1], [[1]*3, [2]*3])
    mx, my = m.compose_maps(4, 2, [("polar", 2, 2, 1, 2), ("rotate", 90, 2, 2)])
    np.testing.assert_allclose(mx[1], [2,4,2,0], atol=1e-6)
    np.testing.assert_allclose(my[1], [0,2,4,2], atol=1e-6)
    with pytest.raises(ValueError):
        m.compose_maps(1, 1, [("remap", x, y[:-1])])
    with pytest.raises(ValueError):
        m.compose_maps(1, 1, [("rotate", 1, 0, 0, 0)])


@pytest.mark.parametrize("mode", ["preview", "geometry", "model"])
def test_deferred_stream(mode):
    raw = np.random.default_rng(42).integers(0, 1024, (64, 64), dtype=np.uint16)
    pipe = m.IspPipeline(raw_only=True, raw_steps=())
    maps = None if mode == "preview" else m.compose_maps(32, 32, [("crop", 8, 8)])
    opts = dict(width=16, height=16, swap_rb=True) if mode == "model" else None
    read = []

    def camera():
        for i in range(2):
            read.append(i)
            yield raw.copy()

    stream = pipe.run_stream(camera(), maps=maps, normalize=opts, workspace=m.IspWorkspace())
    assert read == []
    result = next(stream)
    assert read == [0]
    expected = pipe.run(raw.copy())
    if maps is not None:
        expected = m.remap(expected, *maps)
    if opts is not None:
        expected = m.resize_normalize(expected, **opts)
    np.testing.assert_array_equal(result, expected)
    stream.close()
    assert read == [0]
