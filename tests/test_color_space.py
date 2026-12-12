import numpy as np
import pytest

from color_reference import forward, inverse
import mars_isp as mars


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
@pytest.mark.parametrize("space,tol", [("xyz", 1e-7), ("lab", 5e-6), ("yuv", 2e-7)])
def test_color_reference_and_roundtrip(dtype, space, tol):
    rng = np.random.default_rng(42)
    if dtype == "float32":
        rgb = rng.random((65, 81, 3), dtype=np.float32)
    else:
        rgb = rng.integers(0, np.iinfo(dtype).max + 1, (65, 81, 3), dtype=dtype)
    rgb = rgb[:, ::-1]
    encode = getattr(mars, "rgb_to_" + space)
    decode = getattr(mars, space + "_to_rgb")
    dst = np.empty(rgb.shape, "f4")
    assert encode(rgb, out=dst) is dst
    np.testing.assert_allclose(dst, forward(rgb, space), atol=tol, rtol=0)
    actual = decode(dst)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, inverse(dst, space), atol=1e-7, rtol=0)
    restored = np.empty(rgb.shape, dtype=dtype)
    assert decode(dst, dtype=rgb.dtype, out=restored) is restored
    error = {"float32": 3e-6, "uint8": 0, "uint16": 1}[dtype]
    np.testing.assert_allclose(restored, rgb, atol=error, rtol=0)


def test_color_patches():
    rgb = np.array([[[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], "f4")
    xyz = mars.rgb_to_xyz(rgb)
    np.testing.assert_allclose(xyz[0, 1], [.950455927, 1, 1.089057751], atol=1e-7)
    lab = mars.rgb_to_lab(rgb)
    np.testing.assert_allclose(lab[0], [[0, 0, 0], [100, 0, 0], [53.23712, 80.09011, 67.20326],
                                       [87.73552, -86.18160, 83.18662], [32.30087, 79.19527, -107.85547]],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(mars.rgb_to_yuv(rgb)[0, 2], [.299, -.147108, .614777], atol=1e-7)
    delta = np.empty((1, 5), "f4")
    assert mars.delta_e76(lab, lab, out=delta) is delta
    assert not delta.any()
    np.testing.assert_allclose(mars.delta_e76(lab, lab + np.array([0, 3, 4], "f4")), 5, atol=1e-5)
    gray = np.repeat(np.array([0.003, .04045, .05, .5, 1], "f4")[None, :, None], 3, axis=2)
    np.testing.assert_allclose(mars.rgb_to_lab(gray)[..., 1:], 0, atol=1e-6)
    np.testing.assert_allclose(mars.xyz_to_rgb(mars.rgb_to_xyz(gray)), gray, atol=1e-7)


def test_color_validation():
    a = np.ones((3, 4, 3), "f4")
    for fn in (lambda: mars.rgb_to_lab(a, out=a), lambda: mars.rgb_to_xyz(a[..., :2]),
               lambda: mars.rgb_to_yuv(a.astype("f8")), lambda: mars.lab_to_rgb(a.astype("u1")),
               lambda: mars.xyz_to_rgb(a, dtype="f8"), lambda: mars.delta_e76(a, a[1:]),
               lambda: mars.delta_e76(a, a, out=a.reshape(-1)[:12].reshape(3, 4))):
        with pytest.raises(ValueError):
            fn()
    for v in (np.nan, np.inf, -np.inf):
        a[1, 1, 1] = v
        for fn in (mars.rgb_to_lab, mars.xyz_to_rgb, mars.yuv_to_rgb, mars.lab_to_rgb):
            with pytest.raises(ValueError):
                fn(a)
        with pytest.raises(ValueError):
            mars.delta_e76(a, a)


def test_parallel_color_results():
    rgb = np.random.default_rng(17).integers(0, 256, (311, 513, 3), dtype=np.uint8)

    def run():
        lab = mars.rgb_to_lab(rgb)
        return (mars.rgb_to_xyz(rgb), mars.rgb_to_yuv(rgb), lab, mars.lab_to_rgb(lab),
                mars.delta_e76(lab, lab[::-1]))

    try:
        mars.set_num_threads(1)
        expected = run()
        mars.set_num_threads(4)
        for first, second in zip(expected, run()):
            np.testing.assert_array_equal(first, second)
    finally:
        mars.set_num_threads(0)
