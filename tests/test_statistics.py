import numpy as np
import pytest

import mars_isp as mars


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_statistics_matches_numpy(dtype, channels):
    rng = np.random.default_rng(42)
    raw = rng.integers(0, np.iinfo(dtype).max + 1, (67, 87, channels), dtype=dtype)
    raw[::3] = 0
    src = raw[:, ::-1]
    mask = (rng.random(src.shape[:2]) > 0.35)[:, ::-1]
    q = (100, 0.1, 50, 50, 99.99, 0, 5, 17.5, 90)
    for roi, selection in [(None, None), ((3, 2, 79, 63), mask), (None, mask.astype("u1") * 7)]:
        x, y, w, h = roi or (0, 0, 87, 67)
        data = src[y:y+h, x:x+w].reshape(-1, channels)
        if selection is not None:
            data = data[selection[y:y+h, x:x+w].ravel() != 0]
        for separate in (False, True):
            result = mars.statistics(src, mask=selection, roi=roi, per_channel=separate,
                                     percentiles=q, histogram=True, ddof=1)
            rows = result if separate else (result,)
            assert len(rows) == (channels if separate else 1)
            for i, row in enumerate(rows):
                samples = data[:, i] if separate else data.ravel()
                assert row["count"] == samples.size
                assert row["count_nonzero"] == np.count_nonzero(samples)
                assert row["sum"] == int(samples.sum())
                assert (row["min"], row["max"]) == (samples.min(), samples.max())
                np.testing.assert_allclose([row["mean"], row["var"], row["std"]],
                                           [samples.mean(), samples.var(ddof=1), samples.std(ddof=1)],
                                           rtol=1e-12)
                np.testing.assert_allclose(row["percentiles"], np.percentile(samples, q), atol=1e-9)
                np.testing.assert_array_equal(row["histogram"], np.bincount(
                    samples, minlength=np.iinfo(dtype).max + 1))


def test_saturation_and_parallel_reduction():
    a = np.full((1025, 1025), 65535, dtype=np.uint16)
    a[-1, -1] -= 1
    mask = np.ones_like(a, dtype=bool)
    result = mars.statistics(a, mask=mask, percentiles=(0, 50, 100))
    assert result["sum"] == a.size * 65535 - 1
    assert result["var"] == pytest.approx((a.size - 1) / a.size**2, rel=1e-12, abs=0)
    assert result["percentiles"] == (65534, 65535, 65535)
    assert result == mars.statistics(a, percentiles=(0, 50, 100))


def test_statistics_validation():
    a = np.ones((2, 3), dtype=np.uint8)
    for bad in (a.astype("f8"), a.astype(">u2"), a[:0], a.ravel(), np.zeros((2, 3, 5), "u1")):
        with pytest.raises(ValueError):
            mars.statistics(bad)
    for options in (dict(mask=a.T), dict(mask=a.astype("u2")), dict(mask=a * 0),
                    dict(roi=(-1, 0, 2, 1)), dict(roi=(0, 0, 0, 1)), dict(roi=(0, 0, 2**65, 1)),
                    dict(ddof=-1), dict(ddof=6), dict(percentiles=[-1]),
                    dict(percentiles=[float("nan")]), dict(percentiles=[100.1])):
        with pytest.raises(ValueError):
            mars.statistics(a, **options)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
def test_selective_statistics(dtype):
    a = np.random.default_rng(42).integers(0, 100, (351, 429, 3)).astype(dtype)
    if dtype == "float32":
        a = (a - 51) / np.float32(3)
    a = a[:, ::-1]
    mask = a[:, :, 0] > 4
    allowed = np.zeros_like(mask)
    allowed[7:347, 5:420] = mask[7:347, 5:420]
    options = dict(roi=(5, 7, 415, 340), mask=mask)
    data = a[allowed].astype(np.float64)
    for field in ("sum", "mean", "var", "std", "count_nonzero"):
        expected = getattr(np, field)(data)
        assert mars.statistics(a, fields=field, **options) == {field: pytest.approx(expected)}
        actual = getattr(mars, field)(a, per_channel=True, **options)
        np.testing.assert_allclose(actual, getattr(np, field)(data, axis=0), rtol=1e-10)
    for field in ("argmin", "argmax"):
        indices = np.flatnonzero(allowed)
        ref = getattr(np, field)(data)
        assert getattr(mars, field)(a, **options) == indices[ref // 3] * 3 + ref % 3
        rows = mars.statistics(a, fields=(field,), per_channel=True, percentiles=(50,), **options)
        assert [r[field] for r in rows] == list(indices[getattr(np, field)(data, axis=0)])
        np.testing.assert_allclose([r["percentiles"][0] for r in rows], np.median(data, axis=0))
    np.testing.assert_allclose(mars.quantile(a, [1, .2, .5, 0], **options),
                               np.quantile(data, [1, .2, .5, 0]))
    assert mars.median(a, **options) == np.median(data)
    assert mars.percentile(a, 95, **options) == pytest.approx(np.percentile(data, 95))
    assert mars.var(a, ddof=1, **options) == pytest.approx(np.var(data, ddof=1))


def test_float_nonfinite_and_precision():
    a = np.array([[[np.nan, 0], [1, np.inf]], [[-np.inf, 2], [3, 4]]], dtype="f4")
    with pytest.raises(ValueError, match="NaN"):
        mars.statistics(a)
    left, right = mars.statistics(a, nonfinite="omit", per_channel=True, percentiles=(0, 50, 100))
    assert (left["count"], left["mean"], left["percentiles"]) == (2, 2, (1, 2, 3))
    assert (right["count"], right["mean"], right["percentiles"]) == (3, 2, (0, 2, 4))
    assert mars.mean(a, roi=(1, 1, 1, 1)) == 3.5
    assert mars.sum(np.array([[1e20, 1, -1e20]], "f4")) == 1
    for options in (dict(nonfinite="omit", ddof=2, per_channel=True),
                    dict(nonfinite="ignore"), dict(histogram=True), dict(fields=()),
                    dict(fields="invalid"), dict(nonfinite="omit", roi=(0, 0, 1, 1), per_channel=True)):
        with pytest.raises(ValueError):
            mars.statistics(a, **options)
    with pytest.raises(ValueError):
        mars.quantile(a, 1.1)


def test_float_thread_limits_and_ties():
    a = np.random.default_rng(42).standard_normal((513, 641), dtype=np.float32)
    a[0, 0] = a[-1, -1] = -100
    a[0, 1] = a[512, 0] = 100
    fields = ("mean", "std", "argmin", "argmax")
    try:
        mars.set_num_threads(1)
        first = mars.statistics(a, fields=fields)
        mars.set_num_threads(4)
        assert mars.statistics(a, fields=fields) == first
    finally:
        mars.set_num_threads(0)
    assert first["argmin"] == 0 and first["argmax"] == 1
    assert first["std"] == pytest.approx(a.std(dtype=np.float64), rel=1e-12)
