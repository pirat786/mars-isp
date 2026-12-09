"""Minimal uncompressed 16-bit Bayer CFA DNG writer (compatible with LibRaw / rawpy)."""
from __future__ import annotations

import struct

_CFA = {
    "rggb": bytes((0, 1, 1, 2)),
    "grbg": bytes((1, 0, 2, 1)),
    "gbrg": bytes((1, 2, 0, 1)),
    "bggr": bytes((2, 1, 1, 0)),
}

_COLOR_MATRIX1 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _tag(code: int, typ: int, count: int, value: int) -> bytes:
    return struct.pack("<HHII", code, typ, count, value)


def _u32(data: bytes) -> int:
    return struct.unpack("<I", data[:4].ljust(4, b"\x00"))[0]


def _ascii(text: str) -> bytes:
    raw = (text or "Mars")[:63].encode("ascii", "replace") + b"\x00"
    if len(raw) % 2:
        raw += b"\x00"
    return raw


def _srational_matrix(matrix) -> bytes:
    parts = []
    for row in matrix:
        for value in row:
            num = int(round(float(value) * 10000.0))
            parts.append(struct.pack("<ii", num, 10000))
    return b"".join(parts)


def _srational_ones(count: int) -> bytes:
    return b"".join(struct.pack("<ii", 1, 1) for _ in range(count))


def write_dng(
    path: str,
    plane,
    *,
    kind: str = "rggb",
    white_level: int = 1023,
    black_level: float = 0.0,
    camera_model: str = "Mars5470S-18uc",
) -> None:
    """Write an uncompressed 16-bit Bayer CFA DNG file."""
    import numpy as np

    arr = np.asarray(plane)
    if arr.ndim != 2:
        raise ValueError("DNG requires a 2D Bayer plane")
    if arr.dtype != np.uint16:
        arr = np.clip(arr, 0, 65535).astype(np.uint16)
    arr = np.ascontiguousarray(arr)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    payload = arr.tobytes(order="C")
    cfa = _CFA.get(str(kind).lower(), _CFA["rggb"])
    model = _ascii(camera_model)
    make = _ascii("ContrasTech")
    matrix = _srational_matrix(_COLOR_MATRIX1)
    neutral = _srational_ones(3)
    white = max(int(white_level), 1)
    black = max(int(round(float(black_level))), 0)

    n_tags = 24
    ifd_off = 8
    extra_off = ifd_off + 2 + n_tags * 12 + 4
    cursor = extra_off
    make_off = cursor
    cursor += len(make)
    model_off = cursor
    cursor += len(model)
    matrix_off = cursor
    cursor += len(matrix)
    neutral_off = cursor
    cursor += len(neutral)
    if cursor % 4:
        cursor += 4 - (cursor % 4)
    strip_off = cursor

    tags = [
        _tag(254, 4, 1, 0),
        _tag(256, 4, 1, width),
        _tag(257, 4, 1, height),
        _tag(258, 3, 1, 16),
        _tag(259, 3, 1, 1),
        _tag(262, 3, 1, 32803),
        _tag(271, 2, len(make), make_off),
        _tag(272, 2, len(model), model_off),
        _tag(273, 4, 1, strip_off),
        _tag(274, 3, 1, 1),
        _tag(277, 3, 1, 1),
        _tag(278, 4, 1, height),
        _tag(279, 4, 1, len(payload)),
        _tag(284, 3, 1, 1),
        _tag(33421, 3, 2, _u32(struct.pack("<HH", 2, 2))),
        _tag(33422, 1, 4, _u32(cfa)),
        _tag(50706, 1, 4, _u32(bytes((1, 4, 0, 0)))),
        _tag(50707, 1, 4, _u32(bytes((1, 3, 0, 0)))),
        _tag(50708, 2, len(model), model_off),
        _tag(50714, 4, 1, black),
        _tag(50717, 4, 1, white),
        _tag(50721, 5, 9, matrix_off),
        _tag(50728, 5, 3, neutral_off),
        _tag(50778, 3, 1, 21),
    ]
    if len(tags) != n_tags:
        raise RuntimeError("DNG tag count mismatch")
    header = struct.pack("<2sHI", b"II", 42, ifd_off)
    ifd = struct.pack("<H", n_tags) + b"".join(tags) + struct.pack("<I", 0)
    extra = make + model + matrix + neutral
    extra += b"\x00" * (strip_off - extra_off - len(extra))
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(ifd)
        fh.write(extra)
        fh.write(payload)
