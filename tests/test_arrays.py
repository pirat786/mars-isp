import numpy as np
import pytest

import mars_isp as mars


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
@pytest.mark.parametrize("shape", [(17, 29), (15, 11, 2), (267, 515, 3), (9, 7, 4)])
def test_arrays(dtype, shape):
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, shape).astype(dtype)[:, ::-1]
    if dtype == "float32":
        a = (a - 90) / 3
    b = a[::-1]
    mask = rng.integers(0, 2, shape[:2], dtype="u1")
    m = mask if a.ndim == 2 else mask[..., None]
    np.testing.assert_array_equal(mars.where(mask, a, b), np.where(m, a, b))
    np.testing.assert_array_equal(mars.where(a > 13, 9, a), np.where(a > 13, 9, a))
    np.testing.assert_array_equal(mars.clip(a, 12, 57), np.clip(a, 12, 57))
    np.testing.assert_array_equal(mars.copy_contiguous(a), a)
    np.testing.assert_array_equal(mars.interp(a, [0, 2, 133], [0, 5, 1]),
                                  np.interp(a, [0, 2, 133], [0, 5, 1]).astype("f4"))
    if dtype != "float32":
        np.testing.assert_array_equal(mars.bincount(a, 333), np.bincount(a.ravel(), minlength=333))
    for axis in (None, *range(a.ndim)):
        actual = mars.cumsum(a, axis=axis)
        expected = np.cumsum(a, axis=axis)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(mars.roll(a, -1521, axis), np.roll(a, -1521, axis))
        if axis is not None:
            np.testing.assert_array_equal(mars.diff(a, axis), np.diff(a, axis=axis))
            np.testing.assert_array_equal(mars.concatenate([a, b], axis), np.concatenate([a, b], axis))
    for axis in range(-1, a.ndim):
        np.testing.assert_array_equal(mars.stack([a, b], axis), np.stack([a, b], axis))


def test_limits_and_storage():
    bright = np.arange(65520, 65536, dtype="u2")[None, :]
    np.testing.assert_array_equal(mars.normalize(bright), np.arange(16)[None, :] * 4369)
    a = np.array([[0, 65535, 32767]], dtype="u2")
    np.testing.assert_array_equal(mars.bincount(a), np.bincount(a.ravel()))
    high = np.full((2, 65539), 65535, "u2")
    assert mars.cumsum(high)[-1] == high.size * 65535
    np.testing.assert_array_equal(mars.normalize(high, 7, 25), np.full_like(high, 7))
    f = np.array([[-3e38, 0, 3e38]], dtype="f4")
    np.testing.assert_array_equal(mars.normalize(f), [[0, .5, 1]])
    assert np.isnan(mars.interp(np.array([[np.nan]], "f4"), [1], [4])[0, 0])
    mask = a > 0
    assert mars.where(mask, 1000, 0).dtype == np.uint16
    np.testing.assert_array_equal(mars.where(mask, -1.5, 1), np.where(mask, -1.5, 1))
    dst = np.empty_like(a)
    assert mars.roll(a, 1, out=dst) is dst
    assert mars.clip(a, 2, 100, out=dst) is dst
    assert mars.where(mask, 3, a, out=dst) is dst
    np.testing.assert_array_equal(dst, [[0, 3, 3]])
    assert mars.copy_contiguous(a, out=dst) is dst
    assert not np.shares_memory(mars.copy_contiguous(a), a)
    for invalid in (
        lambda: mars.clip(a, 4, 2), lambda: mars.clip(a, 0, np.nan),
        lambda: mars.diff(a, 0), lambda: mars.roll(a, 1, 4),
        lambda: mars.clip(a, 0, 1, out=a), lambda: mars.bincount(f),
        lambda: mars.where(mask, a, -1), lambda: mars.where(mask.T, a, a),
        lambda: mars.interp(a, [0, 0], [1, 2]), lambda: mars.interp(a, [0, 1], [1]),
        lambda: mars.stack([a, a.T]), lambda: mars.concatenate([a, f]),
        lambda: mars.cumsum(a, 0, out=dst), lambda: mars.clip(a.astype(">u2"), 0, 1),
    ):
        with pytest.raises(ValueError):
            invalid()


def test_parallel_results():
    a = np.arange(513 * 337 * 3, dtype="u2").reshape(513, 337, 3)
    def run():
        return (mars.where(a[..., 0] > 32767, a, 0), mars.diff(a, 1), mars.roll(a, 7, 1),
                mars.cumsum(a, 1), mars.concatenate([a, a[:, :5]], 1))
    try:
        mars.set_num_threads(1)
        serial = run()
        mars.set_num_threads(4)
        for expected, result in zip(serial, run()):
            np.testing.assert_array_equal(result, expected)
    finally:
        mars.set_num_threads(0)
