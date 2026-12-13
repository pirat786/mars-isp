"""Linux USB3 Vision / GenICam capture bindings via libaravis-0.8."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
import sys

from mars_isp._ffi import (
    _C_INT,
    _C_INT64,
    _C_PTR,
    _C_TEXT,
    _isp_function,
    _native_lib,
)


class AravisError(RuntimeError):
    """A native Aravis operation failed."""


@lru_cache(maxsize=None)
def _aravis_function(operation: str, types: tuple, result=_C_INT):
    name = f"mars_aravis_{operation}_v1"
    function = getattr(_native_lib(), name, None)
    if function is None:
        raise AravisError(f"Native Aravis operation unavailable: {operation}")
    function.argtypes = types
    function.restype = result
    return function


def _aravis_check(operation: str, status: int) -> None:
    if status:
        raise AravisError(f"Aravis {operation} failed ({status})")


def _aravis_text(value: str) -> bytes:
    if "\0" in value:
        raise ValueError("Aravis names and feature values cannot contain NUL")
    return value.encode("utf-8")


def discover() -> list[tuple[str, str, str]] | None:
    """Return ID, protocol and serial, or None if discovery must use the Python backend."""
    visitor = ctypes.CFUNCTYPE(None, _C_TEXT, _C_TEXT, _C_TEXT, _C_PTR)
    discover_fn = _isp_function("call_camera_aravis_discover_v1", (visitor, _C_PTR))
    if discover_fn is None:
        return None
    devices: list[tuple[str, str, str]] = []

    @visitor
    def receive(ident, protocol, serial, _context):
        devices.append(tuple((field or b"").decode("utf-8", errors="replace")
                             for field in (ident, protocol, serial)))

    return devices if discover_fn(receive, None) == 0 else None


class _AravisControls(ctypes.Structure):
    _fields_ = [("exposure_mode", _C_TEXT), ("test_image", _C_TEXT), ("values", ctypes.c_double * 7)]


class _AravisControlsV2(ctypes.Structure):
    _fields_ = [
        ("exposure_mode", _C_TEXT),
        ("test_image", _C_TEXT),
        ("values", ctypes.c_double * 7),
        ("reverse_x", ctypes.c_int8),
        ("reverse_y", ctypes.c_int8),
    ]


class _AravisFrameFormat(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 64), ("kind", ctypes.c_uint8),
                ("bits", ctypes.c_uint8), ("packing", ctypes.c_uint8)]


class _FrameInfo(ctypes.Structure):
    _fields_ = [
        ("buffer", _C_PTR), ("data", _C_PTR), ("size", ctypes.c_size_t),
        ("width", _C_INT), ("height", _C_INT), ("padding", _C_INT),
        ("status", _C_INT), ("pixel_format", ctypes.c_uint),
    ]


class AravisFrame:
    """A popped buffer. Copy data before returning it to the stream."""

    def __init__(self, stream, info):
        self._stream = stream
        self._info = info
        self._data = None
        self._native_aravis_pointer = info.buffer

    def get_status(self):
        return self._info.status

    def get_image_width(self):
        return self._info.width

    def get_image_height(self):
        return self._info.height

    def get_image_padding(self):
        return self._info.padding

    def get_data_size(self):
        return self._info.size

    @property
    def pixel_format(self):
        return self._info.pixel_format

    def get_data(self):
        if not self._native_aravis_pointer:
            raise AravisError("Frame is already recycled")
        if self._data is None:
            self._data = ctypes.string_at(self._info.data, self._info.size) if self._info.data else b""
        return self._data

    def close(self):
        pointer, self._native_aravis_pointer = self._native_aravis_pointer, None
        if pointer is not None:
            self._stream._requeue(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class AravisStream:
    """Rust-owned queue for one acquisition consumer."""

    def __init__(self, camera, pointer):
        self._camera = camera
        self._native_aravis_pointer = pointer
        self._pop = _aravis_function("pop", (_C_PTR, ctypes.c_uint64, _C_INT, ctypes.POINTER(_FrameInfo)))
        self._push = _aravis_function("requeue", (_C_PTR, _C_PTR), None)
        self._unref = _aravis_function("unref", (_C_PTR,), None)
        self._outstanding = 0

    def _pop_frame(self, timeout_us, latest):
        if not 0 <= timeout_us <= 2**64 - 1:
            raise ValueError("Invalid frame timeout")
        if not self._native_aravis_pointer:
            raise AravisError("Stream is closed")
        info = _FrameInfo()
        status = self._pop(self._native_aravis_pointer, timeout_us, latest, ctypes.byref(info))
        if status == 1:
            return None
        _aravis_check("pop", status)
        self._outstanding += 1
        return AravisFrame(self, info)

    def timeout_pop_buffer(self, timeout_us):
        return self._pop_frame(timeout_us, False)

    def pop_latest_buffer(self, timeout_us):
        return self._pop_frame(timeout_us, True)

    def try_pop_buffer(self):
        return self.timeout_pop_buffer(0)

    def _requeue(self, pointer):
        self._push(self._native_aravis_pointer, pointer)
        self._outstanding -= 1

    def push_buffer(self, buffer):
        if buffer._stream is not self:
            raise ValueError("Cannot queue a frame on another stream")
        buffer.close()

    def close(self):
        if self._outstanding:
            raise AravisError("Recycle outstanding frames before closing the stream")
        pointer, self._native_aravis_pointer = self._native_aravis_pointer, None
        if pointer:
            self._unref(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        pointer, self._native_aravis_pointer = getattr(self, "_native_aravis_pointer", None), None
        if pointer:
            self._unref(pointer)


class AravisCamera:
    """An Aravis 0.8 camera session using Rust. Serialize calls to each camera."""

    def __init__(self, device_id):
        self._pointer = None
        self._mars_acq = False
        self._unref = _aravis_function("unref", (_C_PTR,), None)
        open_camera = _aravis_function("open", (_C_TEXT, ctypes.POINTER(_C_PTR)))
        pointer = _C_PTR()
        _aravis_check("open", open_camera(_aravis_text(device_id), ctypes.byref(pointer)))
        self._pointer = pointer

    @classmethod
    def new(cls, device_id):
        return cls(device_id)

    def _call(self, operation, types, *values):
        if not self._pointer:
            raise AravisError("Camera is closed")
        function = _aravis_function(operation, (_C_PTR, *types))
        _aravis_check(operation, function(self._pointer, *values))

    def _get(self, feature_type, c_type, feature):
        value = c_type()
        operation = f"get_{feature_type}" if feature_type != "integer_increment" else feature_type
        self._call(operation, (_C_TEXT, ctypes.POINTER(c_type)), _aravis_text(feature), ctypes.byref(value))
        return value.value

    def _set(self, feature_type, c_type, feature, value):
        self._call(f"set_{feature_type}", (_C_TEXT, c_type), _aravis_text(feature), value)

    def get_string(self, feature):
        return (self._get("string", _C_TEXT, feature) or b"").decode("utf-8", errors="replace")

    def set_string(self, feature, value):
        self._set("string", _C_TEXT, feature, _aravis_text(value))

    def get_boolean(self, feature):
        return bool(self._get("boolean", _C_INT, feature))

    def set_boolean(self, feature, value):
        self._set("boolean", _C_INT, feature, bool(value))

    def get_integer(self, feature):
        return self._get("integer", _C_INT64, feature)

    def set_integer(self, feature, value):
        self._set("integer", _C_INT64, feature, value)

    def get_integer_increment(self, feature):
        return self._get("integer_increment", _C_INT64, feature)

    def get_float(self, feature):
        return self._get("float", ctypes.c_double, feature)

    def set_float(self, feature, value):
        self._set("float", ctypes.c_double, feature, value)

    def execute_command(self, feature):
        self._call("execute", (_C_TEXT,), _aravis_text(feature))

    def get_device(self):
        return self

    def get_width(self):
        return self.get_integer("Width")

    def get_height(self):
        return self.get_integer("Height")

    def _dimensions(self, operation, size=2):
        values = (_C_INT * size)()
        self._call(operation, (ctypes.POINTER(_C_INT),), values)
        return tuple(values)

    def get_sensor_size(self):
        return self._dimensions("sensor_size")

    def get_width_bounds(self):
        return self._dimensions("width_bounds")

    def get_height_bounds(self):
        return self._dimensions("height_bounds")

    def get_region(self):
        return self._dimensions("region", 4)

    def set_region(self, x, y, width, height):
        self._call("set_region", (_C_INT,) * 4, x, y, width, height)

    def set_binning(self, x, y):
        self._call("set_binning", (_C_INT, _C_INT), x, y)

    @property
    def supports_native_policy(self):
        library = _native_lib()
        return all(hasattr(library, f"mars_aravis_{name}_v1") for name in
                   ("apply_controls", "pick_format", "apply_roi"))

    def apply_capture_controls(self, *, exposure_auto=None, shutter=None, gain=None,
                               test_image="off", brightness=None, contrast=None,
                               saturation=None, sharpness=None, ev=None,
                               reverse_x: bool | None = False, reverse_y: bool | None = False):
        """Apply the Mars exposure, gain and raw-capture controls."""
        mode = _aravis_text(exposure_auto.capitalize()) if exposure_auto is not None else None
        test_image = test_image or "off"
        pattern = "Off" if test_image == "off" else f"TestImage{test_image}"
        values = (shutter, gain, brightness, contrast, saturation, sharpness, ev)
        c_vals = (ctypes.c_double * 7)(
            *(float(value) if value is not None else float("nan") for value in values)
        )
        lib = _native_lib()
        if hasattr(lib, "mars_aravis_apply_controls_v2"):
            rx = -1 if reverse_x is None else (1 if reverse_x else 0)
            ry = -1 if reverse_y is None else (1 if reverse_y else 0)
            controls = _AravisControlsV2(mode, _aravis_text(pattern), c_vals, rx, ry)
            self._call("apply_controls_v2", (ctypes.POINTER(_AravisControlsV2),), ctypes.byref(controls))
            return
        controls = _AravisControls(mode, _aravis_text(pattern), c_vals)
        self._call("apply_controls", (ctypes.POINTER(_AravisControls),), ctypes.byref(controls))

    def pick_capture_format(self, prefer_10bit=True, *, prefer_bits: int | None = None):
        """Return (kind, bits, packing, name), or None if no candidate is accepted."""
        if not self._pointer:
            raise AravisError("Camera is closed")
        selected = _AravisFrameFormat()
        lib = _native_lib()
        if prefer_bits is not None and hasattr(lib, "mars_aravis_pick_format_v2"):
            select = _aravis_function("pick_format_v2", (_C_PTR, _C_INT, ctypes.POINTER(_AravisFrameFormat)))
            status = select(self._pointer, int(prefer_bits), ctypes.byref(selected))
            op = "pick_format_v2"
        else:
            select = _aravis_function("pick_format", (_C_PTR, _C_INT, ctypes.POINTER(_AravisFrameFormat)))
            status = select(self._pointer, bool(prefer_10bit), ctypes.byref(selected))
            op = "pick_format"
        if status == 1:
            return None
        _aravis_check(op, status)
        kinds = ("rggb", "bggr", "grbg", "gbrg", "rgb8", "bgr8", "mono")
        kind = kinds[selected.kind] if selected.kind < len(kinds) else "mono"
        pack_name = ("8", "16", "packed10" if selected.bits <= 10 else "packed12")[selected.packing]
        return (kind, selected.bits, pack_name, selected.name.decode("utf-8", errors="replace"))

    def apply_normalized_roi(self, roi):
        """Apply (x0, y0, x1, y1) and return its actual pixel region, or None."""
        if not self._pointer:
            raise AravisError("Camera is closed")
        coords = (ctypes.c_double * 4)(*roi)
        result = (_C_INT * 4)()
        apply = _aravis_function("apply_roi", (_C_PTR, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(_C_INT)))
        status = apply(self._pointer, coords, result)
        if status == 1:
            return None
        _aravis_check("apply_roi", status)
        return tuple(result)

    def configure_software_trigger(self, enabled):
        if not self._pointer:
            raise AravisError("Camera is closed")
        configure = _aravis_function("configure_trigger", (_C_PTR, _C_INT))
        result = configure(self._pointer, bool(enabled))
        if result < 0:
            _aravis_check("configure_trigger", result)
        return bool(result)

    def software_trigger(self):
        self._call("software_trigger", ())

    def start_acquisition(self):
        if not self._mars_acq:
            self._call("start", ())
            self._mars_acq = True

    def stop_acquisition(self):
        if self._mars_acq:
            self._call("stop", ())
            self._mars_acq = False

    def create_capture_stream(self, buffers=8):
        if not 1 <= buffers <= 64:
            raise ValueError("Expected 1 to 64 capture buffers")
        _aravis_function("pop", (_C_PTR, ctypes.c_uint64, _C_INT, ctypes.POINTER(_FrameInfo)))
        _aravis_function("requeue", (_C_PTR, _C_PTR), None)
        stream = _C_PTR()
        self._call("stream", (ctypes.c_uint, ctypes.POINTER(_C_PTR)), buffers, ctypes.byref(stream))
        return AravisStream(self, stream)

    def close(self):
        if self._pointer:
            try:
                self.stop_acquisition()
            finally:
                pointer, self._pointer = self._pointer, None
                self._unref(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except AravisError:
            pass


class AravisBackend:
    """Discovery plus camera factory for clients migrating from PyGObject."""

    Camera = AravisCamera

    class BufferStatus:
        SUCCESS = 0

    def __init__(self):
        _aravis_function("open", (_C_TEXT, ctypes.POINTER(_C_PTR)))
        self.update_device_list()

    def update_device_list(self, *, force=False):
        devices = discover()
        if devices is None:
            raise AravisError("Native Aravis discovery unavailable")
        self._devices = devices

    def get_n_devices(self):
        return len(self._devices)

    def get_device_id(self, index):
        return self._devices[index][0]


@lru_cache(maxsize=1)
def _load_bayer_stream_abi():
    setting = os.environ.get("MARS_ISP_BAYER_STREAM", os.environ.get("CALL_CAMERA_RUST_BAYER_STREAM"))
    if setting == "0":
        return None
    library = _native_lib()
    read = getattr(library, "call_camera_aravis_read_bayer8_v1", None)
    copy = getattr(library, "call_camera_aravis_copy_bayer8_v1", None)
    if read is None or copy is None:
        return None
    p, i = ctypes.c_void_p, ctypes.c_int
    read.argtypes = [p, ctypes.c_uint64, p, i, i, ctypes.POINTER(ctypes.c_uint64)]
    copy.argtypes = [p, p, i, i]
    read.restype = copy.restype = i
    return read, copy


class NativeBayerStream:
    """Read Bayer8 from an existing native AravisStream."""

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
        if not isinstance(stream, AravisStream) or not 0 < min(width, height) <= max(width, height) <= 2**31 - 1:
            return None
        abi = _load_bayer_stream_abi()
        if abi is None:
            return None
        pointer = stream._native_aravis_pointer
        return cls(pointer, (height, width), *abi, stream=stream, log=log) if pointer else None

    def _writable_plane(self, plane):
        return (
            plane.shape == self.shape and plane.dtype.name == "uint8"
            and plane.flags.c_contiguous and plane.flags.writeable
        )

    def verify(self, buffer, reference, scratch):
        """Compare a native read with the copy from the same AravisFrame."""
        from mars_isp._buffers import storage
        from mars_isp.image import Image

        try:
            np = storage(reference)
            height, width = self.shape
            pkg = sys.modules.get("mars_isp")
            frame_cls = getattr(pkg, "AravisFrame", AravisFrame) if pkg is not None else AravisFrame
            self.verified = (
                isinstance(buffer, frame_cls)
                and buffer._stream is self._stream
                and bool(buffer._native_aravis_pointer)
                and reference.shape == self.shape
                and self._writable_plane(scratch)
                and not np.shares_memory(reference, scratch)
                and self._copy(buffer._native_aravis_pointer, scratch.ctypes.data, width, height) == 0
                and (reference.buffer == scratch.buffer if isinstance(reference, Image)
                     else np.array_equal(reference, scratch))
            )
        except (AttributeError, TypeError, ValueError):
            self.verified = False
        self.disabled = not self.verified
        if self._log is not None:
            self._log("stream: Rust Bayer8 verified" if self.verified else "stream: using Python Bayer reader after parity check")

    def read_into(self, plane, timeout_us: int = 2_000_000):
        """Return a frame status and time spent waiting in milliseconds."""
        if self.disabled or not self.verified or not self._writable_plane(plane):
            return -1, 0.0
        if timeout_us <= 0:
            raise ValueError("Expected positive timeout_us")
        if self._stream is not None and not self._stream._native_aravis_pointer:
            return -1, 0.0
        height, width = self.shape
        result = self._read(self.pointer, timeout_us, plane.ctypes.data, width, height, ctypes.byref(self._wait))
        if result < 0:
            self.disabled = True
            if self._log is not None:
                self._log(f"stream: Rust Bayer8 reader unavailable ({result}), switching to Python")
        return result, self._wait.value / 1e6
