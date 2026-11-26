"""Python bindings for the Mars ISP and Aravis native library."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading

__all__ = ["available", "discover", "NativeBayerStream", "try_apply"]


@lru_cache(maxsize=1)
def _load_native_mars_library():
    if sys.platform == "win32":
        filename = "call_camera_isp.dll"
    elif sys.platform == "darwin":
        filename = "libcall_camera_isp.dylib"
    else:
        filename = "libcall_camera_isp.so"

    override = os.environ.get("MARS_ISP_LIBRARY") or os.environ.get("CALL_CAMERA_ISP_LIBRARY")
    if override:
        paths = [Path(override).expanduser()]
    elif sys.platform.startswith("linux"):
        paths = [Path.home() / ".local" / "lib" / filename]
    else:
        return None
    for path in paths:
        try:
            return ctypes.CDLL(str(path.resolve(strict=True)))
        except OSError:
            continue
    return None


@lru_cache(maxsize=1)
def _load_stream_isp():
    apply = getattr(_load_native_mars_library(), "call_camera_isp_apply_v1", None)
    if apply is not None:
        pointer = ctypes.c_void_p
        apply.argtypes = [pointer, pointer, ctypes.c_size_t, pointer, pointer, pointer]
        apply.restype = None
    return apply


def available() -> bool:
    """Return whether the native RGB8 ISP can be loaded."""
    return _load_stream_isp() is not None


def discover() -> list[tuple[str, str, str]] | None:
    """Return ID, protocol and serial, or None if discovery must use the Python backend."""
    discover = getattr(_load_native_mars_library(), "call_camera_aravis_discover_v1", None)
    if discover is None:
        return None
    visitor = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p)
    discover.argtypes = [visitor, ctypes.c_void_p]
    discover.restype = ctypes.c_int
    devices = []

    @visitor
    def receive(ident, protocol, serial, _context):
        devices.append(tuple((field or b"").decode("utf-8", errors="replace")
                             for field in (ident, protocol, serial)))

    return devices if discover(receive, None) == 0 else None


@lru_cache(maxsize=1)
def _load_bayer_stream_abi():
    setting = os.environ.get("MARS_ISP_BAYER_STREAM", os.environ.get("CALL_CAMERA_RUST_BAYER_STREAM"))
    if setting == "0":
        return None
    library = _load_native_mars_library()
    read = getattr(library, "call_camera_aravis_read_bayer8_v1", None)
    copy = getattr(library, "call_camera_aravis_copy_bayer8_v1", None)
    if read is None or copy is None:
        return None
    p, i = ctypes.c_void_p, ctypes.c_int
    read.argtypes = [p, ctypes.c_uint64, p, i, i, ctypes.POINTER(ctypes.c_uint64)]
    copy.argtypes = [p, p, i, i]
    read.restype = copy.restype = i
    return read, copy


def _aravis_pointer(obj):
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    return get_pointer(obj.__gpointer__, None)


class NativeBayerStream:
    """Read Bayer8 from an existing PyGObject Aravis stream."""

    def __init__(self, pointer, shape, read, copy, *, stream=None, log=None):
        self.pointer = pointer
        self.shape = shape
        self._read = read
        self._copy = copy
        self._stream = stream
        self._log = log
        self._wait = ctypes.c_uint64()
        self.verified = False
        self.disabled = False

    @classmethod
    def open(cls, stream, width, height, *, log=None):
        """Use the full dimensions of the configured Bayer8 capture region."""
        abi = _load_bayer_stream_abi()
        if abi is None or not 0 < min(width, height) <= max(width, height) <= 2**31 - 1:
            return None
        try:
            from gi.repository import Aravis

            if not isinstance(stream, Aravis.Stream):
                return None
            pointer = _aravis_pointer(stream)
        except Exception as exc:
            if log is not None:
                log(f"stream: native Bayer setup unavailable ({type(exc).__name__})")
            return None
        return cls(pointer, (height, width), *abi, stream=stream, log=log) if pointer else None

    def _writable_plane(self, plane):
        return (
            plane.shape == self.shape and plane.dtype.name == "uint8"
            and plane.flags.c_contiguous and plane.flags.writeable
        )

    def verify(self, buffer, reference, scratch):
        """Compare one native read with a trusted copy of the same GI buffer."""
        import numpy as np

        try:
            height, width = self.shape
            self.verified = (
                reference.shape == self.shape
                and self._writable_plane(scratch)
                and not np.shares_memory(reference, scratch)
                and self._copy(_aravis_pointer(buffer), scratch.ctypes.data, width, height) == 0
                and np.array_equal(reference, scratch)
            )
        except (AttributeError, TypeError, ValueError):
            self.verified = False
        self.disabled = not self.verified
        if self._log is not None:
            self._log("stream: Rust Bayer8 verified" if self.verified else "stream: using Python Bayer reader after parity check")

    def read_into(self, plane):
        """Return a frame status and time spent waiting in milliseconds."""
        if self.disabled or not self.verified or not self._writable_plane(plane):
            return -1, 0.0
        height, width = self.shape
        result = self._read(self.pointer, 2_000_000, plane.ctypes.data, width, height, ctypes.byref(self._wait))
        if result < 0:
            self.disabled = True
            if self._log is not None:
                self._log(f"stream: Rust Bayer8 reader unavailable ({result}), switching to Python")
        return result, self._wait.value / 1e6


_STREAM_ISP_LOCK = threading.Lock()
_stream_isp_key = None
_stream_isp_valid = False
_stream_isp_checking = False


def _run_stream_isp(apply, src, dst, coeff, wb, tone):
    apply(src.ctypes.data, dst.ctypes.data, src.size // 3,
          coeff.ctypes.data, wb.ctypes.data, tone.ctypes.data)


def _verify_stream_isp(cv, apply, matrix, coeff):
    """Check every uint8 triplet against this build of OpenCV's CCM."""
    import numpy as np
    identity = np.arange(256, dtype=np.uint8)
    tables = np.tile(identity, (3, 1))
    chunk_size = 1 << 20
    rgb = np.empty((1024, 1024, 3), dtype=np.uint8)
    actual = np.empty_like(rgb)
    codes = np.arange(chunk_size, dtype=np.uint32).reshape(1024, 1024)
    rgb[:, :, 1] = codes >> 8
    rgb[:, :, 2] = codes
    for start in range(0, 1 << 24, chunk_size):
        rgb[:, :, 0] = (codes + start) >> 16
        _run_stream_isp(apply, rgb, actual, coeff, tables, identity)
        if not np.array_equal(actual, cv.transform(rgb, matrix)):
            return False
    # Include a tiny array to catch OpenCV builds with different scalar tails.
    tail = rgb[0, :15].copy()
    expected = cv.transform(tail.reshape(1, 15, 3), matrix).reshape(-1, 3)
    out = np.empty_like(tail)
    _run_stream_isp(apply, tail, out, coeff, tables, identity)
    return np.array_equal(out, expected)


def _check_stream_isp(cv, apply, key, matrix, coeff, log):
    global _stream_isp_key, _stream_isp_valid, _stream_isp_checking
    valid = False
    try:
        valid = _verify_stream_isp(cv, apply, matrix, coeff)
    except Exception as exc:
        if log is not None:
            log(f"stream: Rust ISP validation failed ({type(exc).__name__})")
    finally:
        with _STREAM_ISP_LOCK:
            _stream_isp_key = key
            _stream_isp_valid = valid
            _stream_isp_checking = False
    if log is not None:
        log("stream: Rust ISP verified" if valid else "stream: using OpenCV ISP after parity check")


def try_apply(cv, src, dst, matrix, wb, tone, *, log=None) -> bool:
    """Apply WB, CCM and tone in place or into dst after OpenCV parity verification.

    Input and output are contiguous H×W×3 uint8 arrays. Pass a float32 3×3
    matrix, a uint8 WB table in OpenCV layout (256×1×3 or 256×3), and a
    contiguous uint8 tone table of length 256. False leaves dst untouched.
    """
    global _stream_isp_checking
    apply = _load_stream_isp()
    if apply is None or not dst.flags.c_contiguous or not dst.flags.writeable:
        return False
    if (
        not src.flags.c_contiguous or src.ndim != 3 or src.shape[2] != 3
        or src.shape != dst.shape or src.dtype.name != "uint8" or src.dtype != dst.dtype
    ):
        return False
    if src.ctypes.data != dst.ctypes.data and abs(src.ctypes.data - dst.ctypes.data) < src.nbytes:
        return False

    if (
        matrix.shape != (3, 3) or matrix.dtype.name != "float32"
        or wb.shape not in ((256, 1, 3), (256, 3)) or wb.dtype.name != "uint8"
        or tone.shape != (256,) or tone.dtype.name != "uint8" or not tone.flags.c_contiguous
    ):
        return False

    import numpy as np

    if not np.all(np.abs(matrix) < 16):
        return False
    key = (cv, matrix.tobytes())
    coeff = np.ascontiguousarray(np.rint(matrix * 1024).astype(np.int16))
    with _STREAM_ISP_LOCK:
        if _stream_isp_key != key:
            if not _stream_isp_checking:
                _stream_isp_checking = True
                threading.Thread(target=_check_stream_isp, name="mars-isp-check", daemon=True,
                                 args=(cv, apply, key, matrix.copy(), coeff, log)).start()
            return False
        if not _stream_isp_valid:
            return False

    tables = np.ascontiguousarray(wb.reshape(256, 3).T)
    if np.shares_memory(dst, tone):
        tone = tone.copy()
    _run_stream_isp(apply, src, dst, coeff, tables, tone)
    return True
