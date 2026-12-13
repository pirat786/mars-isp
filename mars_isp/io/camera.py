"""Camera payloads with independent byte strides."""
from __future__ import annotations

import ctypes as ct
from operator import index

from mars_isp._buffers import default_storage
from mars_isp._ffi import _require_fn
from .formats import imdecode

_FORMATS = ("nv12", "nv21", "i420", "yv12", "yuyv", "uyvy", "rgb565le", "rgb565be")


class _Plane(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("length", ct.c_size_t), ("stride", ct.c_size_t)]


def decode_camera(data, width: int, height: int, format: str, *, strides=None,
                  matrix="bt601", full_range=False, bgr=False, as_image=None):
    """Decode a packed buffer or tuple of planes to RGB8/BGR8 with no camera I/O.

    Use byte strides including padding. For contiguous 4:2:0 each following plane
    starts after the full padded height of the preceding plane.
    """
    w, h = index(width), index(height)
    fmt = format.lower()
    fmt = {"yuv420": "i420", "rgb565": "rgb565le", "yuy2": "yuyv"}.get(fmt, fmt)
    if w <= 0 or h <= 0 or matrix not in ("bt601", "bt709"):
        raise ValueError("Expected positive dimensions and bt601 or bt709")
    buffers = default_storage(as_image)
    if fmt == "mjpeg":
        from mars_isp.ops.color import convert
        if strides is not None or bytes(memoryview(data).cast("B")[:2]) != b"\xff\xd8":
            raise ValueError("Expected one contiguous JPEG frame")
        frame = imdecode(data, max_bytes=w*h*3)
        if frame.shape[:2] != (h, w):
            raise ValueError("JPEG dimensions differ from requested frame")
        if frame.channels == 1:
            frame = convert(frame, "gray_to_rgb", strict=True)
        if frame.channels != 3:
            raise ValueError("Expected RGB or grayscale JPEG")
        if bgr:
            frame = convert(frame, "swap_rb", strict=True)
        return frame if buffers.__name__ != "numpy" else buffers.asarray(frame)
    if fmt not in _FORMATS:
        raise ValueError(f"Unknown camera pixel format {fmt!r}")
    code = _FORMATS.index(fmt)
    if (code < 6 and w % 2) or (code < 4 and h % 2):
        raise ValueError("4:2:0 needs even dimensions and 4:2:2 needs even width")
    if code < 2:
        layout = [(w, h), (w, h//2)]
    elif code < 4:
        layout = [(w, h), (w//2, h//2), (w//2, h//2)]
    else:
        layout = [(2*w, h)]
    if strides is None:
        strides = [row for row, _ in layout]
    else:
        strides = [index(s) for s in strides]
    if len(strides) != len(layout) or any(
            not row <= s <= ct.c_size_t(-1).value for s, (row, _) in zip(strides, layout)):
        raise ValueError("Expected one valid byte stride per plane")
    if isinstance(data, (tuple, list)):
        if len(data) != len(layout):
            raise ValueError("Incorrect number of camera planes")
        planes = [memoryview(p).cast("B") for p in data]
    else:
        src = memoryview(data).cast("B")
        planes = []
        offset = 0
        for stride, (_, rows) in zip(strides, layout):
            planes.append(src[offset:offset + stride*rows])
            offset += stride*rows
    desc = (_Plane * len(layout))()
    owners = []
    for i, (p, stride, (row, rows)) in enumerate(zip(planes, strides, layout)):
        needed = (rows - 1)*stride + row
        if p.nbytes < needed:
            raise ValueError(f"Camera plane {i} needs at least {needed} bytes")
        if p.readonly:
            ref = ct.c_char_p(p[:needed].tobytes())
            owners.append(ref)
            ptr = ct.cast(ref, ct.c_void_p)
        else:
            ptr = ct.addressof(ct.c_ubyte.from_buffer(p))
        desc[i] = _Plane(ptr, needed, stride)
    out = buffers.empty((h, w, 3), dtype=buffers.uint8)
    fn = _require_fn("mars_isp_camera_rgb_v1", (ct.c_void_p, ct.c_size_t, ct.c_void_p,
                     ct.c_size_t, ct.c_size_t, ct.c_uint32, ct.c_uint32))
    flags = int(bool(full_range)) | (int(matrix == "bt709") << 1) | (int(bool(bgr)) << 2)
    if fn(desc, len(layout), out.ctypes.data, w, h, code, flags):
        raise ValueError("Invalid camera frame")
    return out
