"""Native library loading, FFI helpers, and NumPy buffer validation."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

_C_PTR = ctypes.c_void_p
_C_SIZE = ctypes.c_size_t
_C_INT = ctypes.c_int
_C_FLOAT = ctypes.c_float
_C_TEXT = ctypes.c_char_p
_C_INT64 = ctypes.c_int64
_JpegVisitor = ctypes.CFUNCTYPE(None, _C_PTR, _C_SIZE, _C_PTR)


@lru_cache(maxsize=1)
def _load_native_mars_library():
    if sys.platform == "win32":
        filename = "call_camera_isp.dll"
    elif sys.platform == "darwin":
        filename = "libcall_camera_isp.dylib"
    else:
        filename = "libcall_camera_isp.so"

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
            return ctypes.CDLL(str(path.resolve(strict=True)))
        except OSError:
            continue
    return None


def _native_lib():
    pkg = sys.modules.get("mars_isp")
    loader = getattr(pkg, "_load_native_mars_library", None) if pkg is not None else None
    return loader() if loader is not None else _load_native_mars_library()


@lru_cache(maxsize=None)
def _isp_function(symbol: str, argtypes: tuple, restype=_C_INT):
    fn = getattr(_native_lib(), symbol, None)
    if fn is not None:
        fn.argtypes = list(argtypes)
        fn.restype = restype
    return fn


def _load_versioned_fn(specs: tuple[tuple[int, str, tuple], ...]):
    """Return ``(version, fn)`` for the newest available symbol in ``specs``."""
    for ver, symbol, argtypes in specs:
        fn = _isp_function(symbol, argtypes)
        if fn is not None:
            return ver, fn
    return None


def _load_stream_isp():
    return _isp_function("call_camera_isp_apply_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_PTR), None)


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
    import numpy as np

    if raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    reqs = ["C", "A", "W"] if writeable else ["C", "A"]
    if not raw.flags.c_contiguous or not raw.flags.aligned or (writeable and not raw.flags.writeable):
        return np.require(raw, requirements=reqs)
    return raw


def _require_rgb3d(rgb, *, dtypes=("uint8", "uint16"), writeable: bool = False):
    """Validate an HxWx3 RGB array of allowed dtypes and ensure C/A(/W) flags."""
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3 or rgb.dtype.name not in dtypes:
        return None
    if writeable:
        return rgb if _is_writable_rgb(rgb, dtypes) else None
    return np.require(rgb, requirements=["C", "A"])


def _check_bayer_out(raw, out, shape) -> None:
    import numpy as np

    if out is not None and (
        out.shape != shape or out.dtype != raw.dtype or not out.flags.c_contiguous
        or not out.flags.aligned or not out.flags.writeable or np.shares_memory(raw, out)
    ):
        raise ValueError("Expected a separate, contiguous and writable RGB output buffer")
