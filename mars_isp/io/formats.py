"""Signature-based file and buffer API. Native code owns codec operations."""
from __future__ import annotations

import ctypes as ct
import mmap
import os
from operator import index
from pathlib import Path
import tempfile

from mars_isp._ffi import NativeUnavailableError, _JpegVisitor, _make_bytes_visitor, _require_fn
from mars_isp.image import Image
from .codecs import (_ImageDecodeVisitor, encode_jpeg, encode_png, save_jpeg, save_png)

_P, _N, _U = ct.c_void_p, ct.c_size_t, ct.c_uint32
_NAMES = ("", "png", "jpeg", "tiff", "bigtiff", "webp", "pgm", "ppm", "bmp")
_ALIASES = {"jpg": "jpeg", "tif": "tiff", "btf": "bigtiff", "tf8": "bigtiff"}


class _Page(ct.Structure):
    _fields_ = [("data", _P), ("width", _U), ("height", _U), ("channels", _U), ("bytes", _U)]


def _check(rc):
    if rc == -2:
        raise ValueError("Decoded image exceeds max_bytes")
    if rc == -3:
        raise NativeUnavailableError("Rebuild mars-isp with the requested tiff or webp feature")
    if rc == -4:
        raise OSError("Native image encoder could not write the output")
    if rc:
        raise ValueError("Invalid or unsupported image format, page or pixel layout")


def _read(data, page, max_bytes, metadata):
    page, max_bytes = index(page), index(max_bytes)
    if not 0 <= page <= _N(-1).value or not 1 <= max_bytes <= _N(-1).value:
        raise ValueError("Expected a nonnegative page and a positive byte limit")
    fn = _require_fn("mars_isp_read_image_v1", (_P, _N, _N, _N, _P, _ImageDecodeVisitor, _P))
    info = (_N * 6)()
    result = []

    def receive(ptr, length, w, h, channels, sb, _):
        try:
            image = Image(w, h, channels, "uint16" if sb == 2 else "uint8")
            if image.nbytes != length:
                raise ValueError("Inconsistent decoded length")
            ct.memmove(image.ctypes.data, ptr, length)
            result.append(image)
        except Exception as exc:
            result.append(exc)

    visitor = _ImageDecodeVisitor() if metadata else _ImageDecodeVisitor(receive)
    with memoryview(data).cast("B") as view:
        if not view.nbytes:
            raise ValueError("Empty image buffer")
        if isinstance(data, bytes):
            ptr = data
        elif view.readonly:
            ptr = view.tobytes()
        else:
            ptr = ct.addressof(ct.c_ubyte.from_buffer(view))
        _check(fn(ptr, view.nbytes, page, max_bytes, info, visitor, None))
    if metadata:
        kind, w, h, channels, sb, more = info
        return dict(format=_NAMES[kind], width=w, height=h, channels=channels,
                    dtype="uint16" if sb == 2 else "uint8", page=page, has_next=bool(more),
                    decoded_bytes=w*h*channels*sb)
    if not result:
        raise RuntimeError("Decoder returned no pixels")
    if isinstance(result[0], Exception):
        raise result[0]
    return result[0]


def _file(path, page, max_bytes, metadata):
    with open(path, "rb") as stream:
        if not os.fstat(stream.fileno()).st_size:
            raise ValueError("Empty image file")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as data:
            return _read(data, page, max_bytes, metadata)


def image_info(source, *, page=0, max_bytes=512 << 20) -> dict:
    """Read layout by signature from a path or buffer without decoding the raster."""
    if isinstance(source, (str, os.PathLike)):
        return _file(source, page, max_bytes, True)
    return _read(source, page, max_bytes, True)


def imdecode(data, *, page=0, max_bytes=512 << 20) -> Image:
    """Read an encoded byte buffer, selecting a zero-based TIFF page if needed."""
    return _read(data, page, max_bytes, False)


def _encode(frame, format, path, rows_per_strip, options):
    from mars_isp.ops.arrays import _input
    name = format.lower().lstrip(".")
    name = _ALIASES.get(name, name)
    if not name or name not in _NAMES:
        raise ValueError(f"Unknown image format {format!r}")
    items = list(frame) if isinstance(frame, (list, tuple)) else [frame]
    if not items or (len(items) > 1 and name not in ("tiff", "bigtiff")):
        raise ValueError("Only TIFF supports multiple pages")
    pages = [_input(a) for a in items]
    for a in pages:
        if a.itemsize not in (1, 2) or max(a.shape) > 0xffffffff:
            raise ValueError("Expected uint8 or uint16 image with 32-bit dimensions")
    if name in ("png", "jpeg"):
        if path is None:
            fn = encode_png if name == "png" else encode_jpeg
            return fn(pages[0], strict=True, **options)
        fn = save_png if name == "png" else save_jpeg
        if not fn(path, pages[0], strict=True, **options):
            raise OSError(f"Cannot save {path}")
        return
    if options:
        raise TypeError(f"Unexpected {name} options: {tuple(options)}")
    rows = index(rows_per_strip)
    if not 1 <= rows <= 0xffffffff:
        raise ValueError("Invalid rows_per_strip")
    desc = (_Page * len(pages))(*(
        _Page(a.ctypes.data, a.shape[1], a.shape[0], 1 if a.ndim == 2 else a.shape[2], a.itemsize)
        for a in pages))
    fn = _require_fn("mars_isp_write_image_v1", (_P, _N, _N, _U, ct.c_char_p, _JpegVisitor, _P))
    visit, get_bytes = _make_bytes_visitor()
    encoded_path = None if path is None else str(path).encode("utf8")
    _check(fn(desc, len(desc), _NAMES.index(name), rows, encoded_path, visit, None))
    if path is None:
        data = get_bytes()
        if not data:
            raise OSError("Image encoder returned no data")
        return data


def imencode(frame, format, *, rows_per_strip=64, **options) -> bytes:
    """Encode an image, or a sequence of TIFF pages, to bytes."""
    return _encode(frame, format, None, rows_per_strip, options)


def imwrite(path, frame, *, format=None, rows_per_strip=64, **options) -> None:
    """Write by explicit format or file suffix. Publish only after successful encoding."""
    dest = Path(path)
    name = dest.suffix if format is None else format
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        _encode(frame, name, staging, rows_per_strip, options)
        staging.replace(dest)
    finally:
        staging.unlink(missing_ok=True)
