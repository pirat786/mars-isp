"""Round-trip independent integer encoders against the Rust decoders."""
import random

import numpy as np
import pytest

import mars_isp as mars


def pack(values, bits, mipi):
    if not mipi:
        word = sum(v << (bits * i) for i, v in enumerate(values))
        return word.to_bytes((len(values) * bits + 7) // 8, "little")
    shift = bits - 8
    group = 2 if bits == 12 else 4
    encoded = bytearray()
    for i in range(0, len(values), group):
        sub = values[i:i + group]
        encoded.extend(x >> shift for x in sub)
        low = sum((x % (1 << shift)) << (j * shift) for j, x in enumerate(sub))
        encoded.extend(low.to_bytes(group * shift // 8, "little"))
    return bytes(encoded)


@pytest.mark.parametrize("packing,bits", [
    ("mipi10", 10), ("mipi12", 12), ("mipi14", 14), ("raw12le", 12), ("raw14le", 14),
])
def test_unpack_raw(packing, bits):
    mipi = packing.startswith("mipi")
    rng = random.Random(42)
    for w in ([4, 12, 68] if mipi else range(1, 18)):
        rows = [[0] * w, [(1 << bits) - 1] * w]
        rows.extend([rng.getrandbits(bits) for _ in range(w)] for _ in range(9))
        encoded = [pack(row, bits, mipi) for row in rows]
        buf = b"pad".join(encoded)
        stride = len(encoded[0]) + 3
        out = np.empty((len(rows), w), np.uint16)
        for data in (buf, bytearray(buf), memoryview(buf)):
            assert mars.unpack_raw(data, w, len(rows), packing, stride=stride, out=out) is out
            np.testing.assert_array_equal(out, rows)
        with pytest.raises(ValueError):
            mars.unpack_raw(buf[:-1], w, len(rows), packing, stride=stride)


def test_packed_parallel_rows_and_old_api():
    w, h = 1028, 519
    data = random.Random(43).randbytes((w // 4 * 5 + 7) * h)
    expected = mars.unpack_mono10(data, w, h, padding=7)
    actual = mars.unpack_raw(data, w, h, "MIPI10", stride=w // 4 * 5 + 7)
    np.testing.assert_array_equal(actual, expected)


def test_invalid_packed_input():
    for width, fmt in ((3, "mipi10"), (3, "mipi12"), (2, "mipi14"), (4, "mono12"), (0, "raw14le")):
        with pytest.raises(ValueError):
            mars.unpack_raw(bytes(32), width, 1, fmt)
    for stride in (-1, 2, 1 << 80):
        with pytest.raises(ValueError):
            mars.unpack_raw(bytes(32), 2, 1, "mipi12", stride=stride)
    buf = bytearray(8)
    overlap = np.frombuffer(buf, np.uint16).reshape(2, 2)
    readonly = np.frombuffer(bytes(8), np.uint16).reshape(2, 2)
    for out in (overlap, readonly, np.empty((2, 2), np.uint8),
                np.empty((2, 4), np.uint16)[:, ::2], np.empty((4,), np.uint16)):
        with pytest.raises(ValueError):
            mars.unpack_raw(buf, 2, 2, "mipi12", out=out)
    assert buf == bytes(8)
