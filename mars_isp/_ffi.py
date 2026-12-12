"""Native library loading, FFI helpers, and image buffer validation."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading

from mars_isp._buffers import storage

_C_PTR = ctypes.c_void_p
_C_SIZE = ctypes.c_size_t
_C_INT = ctypes.c_int
_C_FLOAT = ctypes.c_float
_C_TEXT = ctypes.c_char_p
_C_INT64 = ctypes.c_int64
_JpegVisitor = ctypes.CFUNCTYPE(None, _C_PTR, _C_SIZE, _C_PTR)
_LOADED_LIB_PATH: str | None = None
BAYER_PATTERNS = {"RGGB": 0, "BGGR": 1, "GRBG": 2, "GBRG": 3}


def _bayer_pattern_id(pattern: str) -> int | None:
    return BAYER_PATTERNS.get(str(pattern).upper())


class NativeUnavailableError(RuntimeError):
    """Raised when the native mars_isp library or a required symbol cannot be loaded."""


_PLATFORM_LIB_NAMES = {
    "win32": "call_camera_isp.dll",
    "darwin": "libcall_camera_isp.dylib",
}


@lru_cache(maxsize=1)
def _load_native_mars_library():
    global _LOADED_LIB_PATH
    filename = _PLATFORM_LIB_NAMES.get(sys.platform, "libcall_camera_isp.so")

    override = os.environ.get("MARS_ISP_LIBRARY") or os.environ.get("CALL_CAMERA_ISP_LIBRARY")
    paths = []
    if override:
        paths.append(Path(override).expanduser())
    module_file = globals().get("__file__")
    if module_file:
        pkg_dir = Path(module_file).resolve().parent
        paths.append(pkg_dir / filename)
        paths.append(pkg_dir.parent / "target" / "release" / filename)
    if sys.platform.startswith("linux"):
        paths.append(Path.home() / ".local" / "lib" / filename)
    for path in paths:
        try:
            resolved = str(path.resolve(strict=True))
            lib = ctypes.CDLL(resolved)
            _LOADED_LIB_PATH = resolved
            return lib
        except OSError:
            continue
    return None


def _native_lib():
    pkg = sys.modules.get("mars_isp")
    loader = getattr(pkg, "_load_native_mars_library", None) if pkg is not None else None
    return loader() if loader is not None else _load_native_mars_library()


_FN_CACHE: dict[tuple[str, tuple, object], object] = {}


def _isp_function(symbol: str, argtypes: tuple, restype=_C_INT):
    key = (symbol, argtypes, restype)
    cached = _FN_CACHE.get(key)
    if cached is not None:
        return cached
    lib = _native_lib()
    if lib is None:
        return None
    fn = getattr(lib, symbol, None)
    if fn is not None:
        fn.argtypes = list(argtypes)
        fn.restype = restype
        _FN_CACHE[key] = fn
    return fn


def _require_fn(symbol: str, argtypes: tuple, restype=_C_INT, *, strict: bool = True):
    fn = _isp_function(symbol, argtypes, restype)
    if fn is None and strict:
        raise NativeUnavailableError(f"mars_isp native symbol '{symbol}' is unavailable")
    return fn


def _call_checked(fn, symbol: str, *args, strict: bool = True) -> bool:
    rc = fn(*args)
    if rc != 0:
        if strict:
            raise RuntimeError(f"{symbol} failed with status={rc}")
        return False
    return True


def _load_versioned_fn(specs: tuple[tuple[int, str, tuple], ...]):
    """Return ``(version, fn)`` for the newest available symbol in ``specs``."""
    for ver, symbol, argtypes in specs:
        fn = _isp_function(symbol, argtypes)
        if fn is not None:
            return ver, fn
    return None


def _load_stream_isp():
    return _isp_function("call_camera_isp_apply_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_PTR), None)


_VISITOR_TLS = threading.local()


def _make_bytes_visitor():
    """Return a thread-local reusable C callback + getter pair for native buffer-returning functions."""
    pair = getattr(_VISITOR_TLS, "pair", None)
    if pair is None:
        box: list[bytes | None] = [None]

        @_JpegVisitor
        def receive(data, size, _context):
            box[0] = ctypes.string_at(data, size) if (data and size) else None

        pair = (receive, lambda: box[0], box)
        _VISITOR_TLS.pair = pair
    pair[2][0] = None
    return pair[0], pair[1]


def _is_writable_rgb(arr, dtypes=("uint8", "uint16")) -> bool:
    return (
        arr is not None
        and getattr(arr, "ndim", 0) == 3
        and arr.shape[2] == 3
        and arr.dtype.name in dtypes
        and arr.flags.c_contiguous
        and arr.flags.aligned
        and arr.flags.writeable
    )


def _require_bayer2d(raw, *, writeable: bool = False):
    """Validate a 2D uint8/uint16 Bayer plane and ensure C/A(/W) flags."""
    buffers = storage(raw)

    if raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
        return None
    reqs = ["C", "A", "W"] if writeable else ["C", "A"]
    if not raw.flags.c_contiguous or not raw.flags.aligned or (writeable and not raw.flags.writeable):
        return buffers.require(raw, requirements=reqs)
    return raw


def _require_rgb3d(rgb, *, dtypes=("uint8", "uint16"), writeable: bool = False):
    """Validate an HxWx3 RGB array of allowed dtypes and ensure C/A(/W) flags."""
    buffers = storage(rgb)

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3 or rgb.dtype.name not in dtypes:
        return None
    if writeable:
        return rgb if _is_writable_rgb(rgb, dtypes) else None
    if rgb.flags.c_contiguous and rgb.flags.aligned:
        return rgb
    return buffers.require(rgb, requirements=["C", "A"])


def _parse_image_array(src, *, dtypes=("uint8", "uint16"), allowed_ch=(1, 3, 4)):
    """Validate a 2D/3D NumPy image array and return ``(c_arr, h, w, ch, tail_shape)`` or ``None``."""
    buffers = storage(src)

    if src is None or getattr(src, "ndim", 0) not in (2, 3) or src.dtype.name not in dtypes:
        return None
    h, w = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    if h == 0 or w == 0:
        return None
    if src.ndim == 2:
        if allowed_ch and 1 not in allowed_ch:
            return None
    elif ch not in allowed_ch:
        return None
    tail = (ch,) if src.ndim == 3 else ()
    return buffers.require(src, requirements=["C", "A"]), h, w, ch, tail


def _alloc_out_buf(out, shape, dtype, *sources):
    """Return ``out`` if it is a separate, contiguous, writeable buffer of ``shape``/``dtype``, else allocate."""
    buffers = storage(dtype)

    if (
        out is None
        or out.shape != shape
        or out.dtype != dtype
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or not out.flags.aligned
        or any(src is not None and buffers.shares_memory(src, out) for src in sources)
    ):
        return buffers.empty(shape, dtype=dtype)
    return out


def _check_bayer_out(raw, out, shape) -> None:
    buffers = storage(raw)

    if out is not None and (
        out.shape != shape or out.dtype != raw.dtype or not out.flags.c_contiguous
        or not out.flags.aligned or not out.flags.writeable or buffers.shares_memory(raw, out)
    ):
        raise ValueError("Expected a separate, contiguous and writable RGB output buffer")


def set_num_threads(n: int) -> int:
    """Set the Rust thread limit including the caller. Zero restores MARS_ISP_THREADS or OS detection."""
    fn = _isp_function("mars_isp_set_num_threads_v1", (_C_SIZE,), _C_SIZE)
    if fn is None:
        return 1
    return int(fn(max(0, int(n))))


def get_num_threads() -> int:
    """Return the thread limit including the caller. Small jobs may use fewer threads."""
    fn = _isp_function("mars_isp_get_num_threads_v1", (), _C_SIZE)
    if fn is None:
        return 1
    return int(fn())


def simd_caps() -> dict[str, bool]:
    """Return detected native SIMD capabilities."""
    fn = _isp_function("mars_isp_simd_caps_v1", (), ctypes.c_uint32)
    mask = int(fn()) if fn is not None else 0
    return {"avx2": bool(mask & 1), "neon": bool(mask & 2)}


def info() -> dict[str, object]:
    """Return runtime diagnostics for mars_isp (version, ABI, library path, threads, SIMD)."""
    lib = _native_lib()
    abi_fn = _isp_function("mars_isp_abi_version", (), ctypes.c_uint32)
    abi = int(abi_fn()) if abi_fn is not None else 0
    pkg = sys.modules.get("mars_isp")
    ver = getattr(pkg, "__version__", "0.10.2") if pkg is not None else "0.10.2"
    return {
        "version": ver,
        "abi_version": abi,
        "available": lib is not None,
        "library_path": _LOADED_LIB_PATH,
        "threads": get_num_threads(),
        "simd": simd_caps(),
    }


def _filter_args(radius, max_radius, tile_size, memory_limit_mb):
    """Validate before converting to unsigned native arguments."""
    max_mb = min(1048576, _C_SIZE(-1).value >> 20)
    for name, value, low, high in (("radius", radius, 1, max_radius),
                                   ("tile_size", tile_size, 0, 1048576),
                                   ("memory_limit_mb", memory_limit_mb, 0, max_mb)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in {low}..{high}")
    return tile_size, memory_limit_mb << 20


def _run_strip_filter(symbol, buf, params, extra):
    types = (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE)
    if extra:
        types += {
            "mars_isp_sharpen_y": (_C_SIZE, _C_FLOAT, _C_SIZE, _C_SIZE),
            "mars_isp_denoise_bayer": (_C_SIZE, _C_SIZE, _C_SIZE),
        }[symbol]
        fn = _require_fn(symbol + "_v2", types)
    else:
        fn = _isp_function(symbol + "_v1", types)
    if fn is None or buf is None:
        return None
    h, w = buf.shape[:2]
    rc = fn(buf.ctypes.data, w, h, *params, int(buf.itemsize), *extra)
    if rc == -2:
        raise MemoryError(f"{symbol} cannot fit one strip and its halo in memory_limit_mb")
    return buf if rc == 0 else None
