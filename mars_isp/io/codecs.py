"""Native PNG and JPEG encoding/saving bindings."""
from __future__ import annotations

import ctypes
import os
from typing import TYPE_CHECKING

from mars_isp.image import Image
from mars_isp._buffers import default_storage, storage
from mars_isp._ffi import (
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _JpegVisitor,
    NativeUnavailableError,
    _isp_function,
    _make_bytes_visitor,
)

if TYPE_CHECKING:
    import numpy as np


def _resolve_dpi(dpi: float | tuple[float, float] | None) -> tuple[int, int]:
    if dpi is None:
        return (0, 0)
    if isinstance(dpi, (tuple, list)):
        dx, dy = float(dpi[0]), float(dpi[1])
    else:
        dx = dy = float(dpi)
    if dx <= 0 or dy <= 0:
        raise ValueError("dpi must be positive")
    return (min(65535, max(1, int(round(dx)))), min(65535, max(1, int(round(dy)))))


def _resolve_ppm(
    dpi: float | tuple[float, float] | None,
    px_per_meter: int | tuple[int, int] | None,
) -> tuple[int, int]:
    if px_per_meter is not None:
        if isinstance(px_per_meter, (tuple, list)):
            px, py = int(px_per_meter[0]), int(px_per_meter[1])
        else:
            px = py = int(px_per_meter)
        if px <= 0 or py <= 0:
            raise ValueError("px_per_meter must be positive")
        return (px, py)
    if dpi is not None:
        dx, dy = _resolve_dpi(dpi)
        return (max(1, int(round(dx / 0.0254))), max(1, int(round(dy / 0.0254))))
    return (0, 0)


def _prepare_png_array(frame: np.ndarray, *, strict: bool = False):
    if frame is None or getattr(frame, "ndim", 0) not in (2, 3):
        if strict:
            raise ValueError("Expected 2D or 3D NumPy array for PNG encoding")
        return None
    if frame.dtype.name not in ("uint8", "uint16"):
        if strict:
            raise ValueError(f"Unsupported PNG dtype {frame.dtype}; expected uint8 or uint16")
        return None
    if frame.ndim == 2:
        h, w = frame.shape
        ch = 1
    else:
        h, w, ch = frame.shape
        if ch not in (1, 3, 4):
            if strict:
                raise ValueError(f"Unsupported PNG channel count {ch}; expected 1, 3, or 4")
            return None
    if not frame.flags.c_contiguous:
        if strict:
            import numpy as np
            frame = np.ascontiguousarray(frame)
        else:
            return None
    return frame, w, h, ch


def _prepare_jpeg_array(frame: np.ndarray, quality: int, dpi: float | tuple[float, float] | None) -> tuple[int, int, int, int]:
    dpi_x, dpi_y = _resolve_dpi(dpi)
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.name != "uint8"
            or not frame.flags.c_contiguous or not 1 <= quality <= 100):
        raise ValueError("Expected contiguous RGB8 or BGR8 and JPEG quality 1 to 100")
    height, width = frame.shape[:2]
    return width, height, dpi_x, dpi_y


def _invoke_bytes_encoder(fn, *args, name: str, strict: bool) -> bytes | None:
    receive, get_bytes = _make_bytes_visitor()
    status = fn(*args, receive, None)
    data = get_bytes() if status == 0 else None
    if data is None and strict:
        raise RuntimeError(f"{name} failed with status={status}")
    return data


def _encode_path_utf8(path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> bytes:
    raw = os.fspath(path)
    return raw if isinstance(raw, bytes) else raw.encode("utf-8")


def _save_via_native(symbol: str, argtypes: tuple, *args, strict: bool) -> bool:
    fn = _isp_function(symbol, argtypes)
    if fn is None:
        if strict:
            raise NativeUnavailableError(f"{symbol} is unavailable")
        return False
    status = fn(*args)
    if status != 0:
        if strict:
            raise RuntimeError(f"{symbol} failed with status={status}")
        return False
    return True


def encode_jpeg(
    frame: np.ndarray,
    quality: int = 70,
    *,
    bgr: bool = False,
    full_chroma: bool = False,
    dpi: float | tuple[float, float] | None = None,
    strict: bool = False,
) -> bytes | None:
    """Encode a contiguous RGB8/BGR8 frame to JPEG, or return None if unavailable."""
    width, height, dpi_x, dpi_y = _prepare_jpeg_array(frame, quality, dpi)

    encode_v2 = _isp_function(
        "mars_isp_encode_jpeg_v2",
        (_C_PTR, *([_C_INT] * 5), ctypes.c_uint16, ctypes.c_uint16, _JpegVisitor, _C_PTR),
    ) if (dpi_x > 0 or dpi_y > 0) else None
    encode_v1 = _isp_function("mars_isp_encode_jpeg_v1", (_C_PTR, *([_C_INT] * 5), _JpegVisitor, _C_PTR))

    if encode_v2 is None and encode_v1 is None:
        if strict:
            raise NativeUnavailableError("mars_isp_encode_jpeg is unavailable")
        return None

    if encode_v2 is not None:
        return _invoke_bytes_encoder(
            encode_v2, frame.ctypes.data, width, height, quality, bgr, full_chroma, dpi_x, dpi_y,
            name="mars_isp_encode_jpeg", strict=strict,
        )
    return _invoke_bytes_encoder(
        encode_v1, frame.ctypes.data, width, height, quality, bgr, full_chroma,
        name="mars_isp_encode_jpeg", strict=strict,
    )


def save_jpeg(
    path: str | os.PathLike[str],
    frame: np.ndarray,
    quality: int = 70,
    *,
    bgr: bool = False,
    full_chroma: bool = False,
    dpi: float | tuple[float, float] | None = None,
    strict: bool = False,
) -> bool:
    """Encode and write a contiguous RGB8/BGR8 frame directly to a JPEG file."""
    width, height, dpi_x, dpi_y = _prepare_jpeg_array(frame, quality, dpi)
    path_bytes = _encode_path_utf8(path)
    return _save_via_native(
        "mars_isp_save_jpeg_v1",
        (_C_PTR, _C_SIZE, _C_PTR, *([_C_INT] * 5), ctypes.c_uint16, ctypes.c_uint16),
        path_bytes, len(path_bytes), frame.ctypes.data, width, height, quality, bgr, full_chroma, dpi_x, dpi_y,
        strict=strict,
    )


def encode_png(
    frame: np.ndarray,
    level: int = 1,
    *,
    dpi: float | tuple[float, float] | None = None,
    px_per_meter: int | tuple[int, int] | None = None,
    strict: bool = False,
) -> bytes | None:
    """Encode a contiguous Gray/RGB/RGBA (uint8/uint16) frame to PNG, or return None if unavailable."""
    ppm_x, ppm_y = _resolve_ppm(dpi, px_per_meter)
    prepared = _prepare_png_array(frame, strict=strict)
    if prepared is None:
        return None
    buf, width, height, ch = prepared

    encode_v2 = _isp_function(
        "mars_isp_encode_png_v2",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.c_uint32, _JpegVisitor, _C_PTR),
    )
    if encode_v2 is not None:
        return _invoke_bytes_encoder(
            encode_v2, buf.ctypes.data, width, height, ch, int(buf.itemsize), int(level), ppm_x, ppm_y,
            name="mars_isp_encode_png_v2", strict=strict,
        )

    encode_v1 = _isp_function("mars_isp_encode_png_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode_v1 is None or ch != 3:
        if strict:
            raise NativeUnavailableError("mars_isp_encode_png is unavailable for this format")
        return None
    return _invoke_bytes_encoder(
        encode_v1, buf.ctypes.data, width, height, int(buf.itemsize), int(level),
        name="mars_isp_encode_png_v1", strict=strict,
    )


def save_png(
    path: str | os.PathLike[str],
    frame: np.ndarray,
    level: int = 1,
    *,
    dpi: float | tuple[float, float] | None = None,
    px_per_meter: int | tuple[int, int] | None = None,
    strict: bool = False,
) -> bool:
    """Stream-encode a Gray/RGB/RGBA (uint8/uint16) frame directly to a PNG file."""
    ppm_x, ppm_y = _resolve_ppm(dpi, px_per_meter)
    prepared = _prepare_png_array(frame, strict=strict)
    if prepared is None:
        return False
    buf, width, height, ch = prepared
    path_bytes = _encode_path_utf8(path)
    return _save_via_native(
        "mars_isp_save_png_v1",
        (_C_PTR, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.c_uint32),
        path_bytes, len(path_bytes), buf.ctypes.data,
        width, height, ch, int(buf.itemsize), int(level), ppm_x, ppm_y,
        strict=strict,
    )


def encode_png16_gray(raw: np.ndarray, level: int = 3) -> bytes | None:
    """Encode a contiguous 2D uint16 Bayer/grayscale frame to 16-bit PNG in Rust."""
    buffers = storage(raw)

    encode = _isp_function("mars_isp_encode_png16_gray_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode is None or raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype != buffers.uint16:
        return None
    buf = buffers.ascontiguousarray(raw)
    height, width = buf.shape
    receive, get_bytes = _make_bytes_visitor()
    status = encode(buf.ctypes.data, width, height, int(level), receive, None)
    return get_bytes() if status == 0 else None


def compress_strip_bgr(bgr: np.ndarray, adler_in: int = 1, level: int = 1) -> tuple[bytes, int] | None:
    """Fused BGR->RGB + Sub filter + parallel raw deflate (Z_FULL_FLUSH) for IncrementalPng."""
    buffers = storage(bgr)

    fn = _isp_function(
        "mars_isp_compress_strip_bgr_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), _JpegVisitor, _C_PTR),
    )
    if fn is None or bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] != 3 or bgr.dtype != buffers.uint8:
        return None
    buf = buffers.ascontiguousarray(bgr)
    height, width = buf.shape[:2]
    adler_out = ctypes.c_uint32(0)
    receive, get_bytes = _make_bytes_visitor()
    status = fn(buf.ctypes.data, width, height, int(level), int(adler_in) & 0xFFFFFFFF, ctypes.byref(adler_out), receive, None)
    result = get_bytes()
    if status != 0 or result is None:
        return None
    return result, int(adler_out.value)


_ImageDecodeVisitor = ctypes.CFUNCTYPE(None, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR)


def _invoke_image_decoder(symbol: str, data: bytes | bytearray | memoryview, *, strict: bool, as_image=None) -> np.ndarray | Image | None:
    buffers = default_storage(as_image)
    fn = _isp_function(symbol, (_C_PTR, _C_SIZE, _ImageDecodeVisitor, _C_PTR))
    if fn is None:
        if strict:
            raise NativeUnavailableError(f"{symbol} is unavailable")
        return None
    buf = data if isinstance(data, bytes) else memoryview(data).tobytes()
    if not buf:
        if strict:
            raise ValueError("Encoded image buffer is empty")
        return None
    result: list[np.ndarray | Image | None] = [None]

    @_ImageDecodeVisitor
    def receive(ptr, byte_len, width, height, channels, sample_bytes, _ctx):
        if not ptr or not byte_len:
            return
        if sample_bytes not in (1, 2) or byte_len != height * width * channels * sample_bytes:
            return
        dtype = "uint16" if sample_bytes == 2 else "uint8"
        shape = (height, width) if channels == 1 else (height, width, channels)
        arr = buffers.empty(shape, dtype=dtype)
        ctypes.memmove(arr.ctypes.data, ptr, byte_len)
        result[0] = arr

    status = fn(buf, len(buf), receive, None)
    if status != 0 or result[0] is None:
        if strict:
            raise RuntimeError(f"{symbol} failed with status={status}")
        return None
    return result[0]


def decode_png(data: bytes | bytearray | memoryview, *, strict: bool = False, as_image: bool | None = None) -> np.ndarray | Image | None:
    """Decode PNG bytes (8/16-bit Gray/RGB/RGBA/GA/Palette) into Image or ndarray."""
    return _invoke_image_decoder("mars_isp_decode_png_v1", data, strict=strict, as_image=as_image)


def decode_jpeg(data: bytes | bytearray | memoryview, *, strict: bool = False, as_image: bool | None = None) -> np.ndarray | Image | None:
    """Decode JPEG bytes (baseline/progressive RGB8/Gray8) into Image or ndarray."""
    return _invoke_image_decoder("mars_isp_decode_jpeg_v1", data, strict=strict, as_image=as_image)
