"""Live stream ROI helpers, JPEG COM ROI tags, Bayer plane pool, and async encoder pipeline."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading


def parse_stream_roi(text: str | None) -> tuple[float, float, float, float] | None:
    """Parse ``'x0,y0,x1,y1'`` normalized coordinates into a sorted tuple or ``None``."""
    try:
        x0, y0, x1, y1 = (float(v) for v in str(text or "").split(","))
    except ValueError:
        return None
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    return (x0, y0, x1, y1) if x1 - x0 > 1e-4 and y1 - y0 > 1e-4 else None


def flip_roi_norm(
    roi: tuple[float, float, float, float] | None,
    hflip: bool = False,
    vflip: bool = False,
) -> tuple[float, float, float, float] | None:
    """Convert normalized ROI coordinates between sensor and horizontally/vertically flipped display."""
    if roi is None or (not hflip and not vflip):
        return roi
    x0, y0, x1, y1 = roi
    if hflip:
        x0, x1 = 1.0 - x1, 1.0 - x0
    if vflip:
        y0, y1 = 1.0 - y1, 1.0 - y0
    return (x0, y0, x1, y1)


def crop_roi_with_norm(
    frame,
    roi: tuple[float, float, float, float],
    min_side: int = 128,
) -> tuple[object, tuple[float, float, float, float]]:
    """Crop a Bayer/RGB frame using even-aligned bounds (preserving CFA phase) and return a view or packed Image copy and the actual ROI."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = roi
    cw = max(min(int(round((x1 - x0) * w)) & ~1, w & ~1), min(min_side, w & ~1))
    ch = max(min(int(round((y1 - y0) * h)) & ~1, h & ~1), min(min_side, h & ~1))
    cx0 = min(max(int(round(x0 * w)) & ~1, 0), (w - cw) & ~1)
    cy0 = min(max(int(round(y0 * h)) & ~1, 0), (h - ch) & ~1)
    actual = (cx0 / w, cy0 / h, (cx0 + cw) / w, (cy0 + ch) / h)
    from mars_isp.image import Image
    if isinstance(frame, Image):
        from mars_isp.ops.geo import crop
        return crop(frame, cx0, cy0, cw, ch, strict=True), actual
    return frame[cy0:cy0 + ch, cx0:cx0 + cw], actual


def crop_roi(
    frame,
    roi: tuple[float, float, float, float],
    min_side: int = 128,
):
    """Crop a Bayer/RGB frame using even-aligned bounds (preserving CFA phase)."""
    return crop_roi_with_norm(frame, roi, min_side=min_side)[0]


def embed_jpeg_roi_tag(jpeg: bytes, roi: tuple[float, float, float, float] | None) -> bytes:
    """Embed an ``ROI=`` tag into a JPEG COM (``0xFFFE``) segment without re-encoding."""
    if not jpeg or len(jpeg) < 4 or jpeg[:2] != b"\xff\xd8":
        return jpeg
    payload = (
        b"ROI=full"
        if roi is None
        else f"ROI={roi[0]:.5f},{roi[1]:.5f},{roi[2]:.5f},{roi[3]:.5f}".encode("ascii")
    )
    com = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
    insert_at = 2
    if jpeg[2:4] == b"\xff\xe0" and len(jpeg) >= 6:
        app0_len = int.from_bytes(jpeg[4:6], "big")
        if 2 <= app0_len and 4 + app0_len <= len(jpeg):
            insert_at = 4 + app0_len
    return jpeg[:insert_at] + com + jpeg[insert_at:]


def extract_jpeg_roi_tag(jpeg: bytes) -> tuple[bool, tuple[float, float, float, float] | None]:
    """Read an ``ROI=`` tag from a JPEG COM segment, returning ``(has_tag, roi_or_none)``."""
    if not jpeg or len(jpeg) < 4 or jpeg[:2] != b"\xff\xd8":
        return (False, None)
    pos = 2
    n = len(jpeg)
    while pos < n:
        if jpeg[pos] != 0xFF:
            break
        while pos < n and jpeg[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = jpeg[pos]
        pos += 1
        if marker in (0xD9, 0xDA, 0x00):
            break
        if (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(jpeg[pos:pos + 2], "big")
        if seg_len < 2 or pos + seg_len > n:
            break
        if marker == 0xFE:
            payload = jpeg[pos + 2:pos + seg_len]
            if payload.startswith(b"ROI="):
                val = payload[4:].decode("ascii", "ignore").strip()
                if val == "full":
                    return (True, None)
                parsed = parse_stream_roi(val)
                if parsed is not None:
                    return (True, parsed)
        pos += seg_len
    return (False, None)


class PlanePool:
    """Thread-safe pool of reusable contiguous ndarrays to avoid page-fault overhead."""

    def __init__(self, max_planes: int = 8):
        self._max_planes = max(1, int(max_planes))
        self._pool: list = []
        self._lock = threading.Lock()

    def acquire(self, shape: tuple[int, ...], dtype="uint8", *, as_image=None):
        from mars_isp._buffers import default_storage, storage
        np = default_storage(as_image)

        dt = np.dtype(dtype)
        with self._lock:
            for i, cand in enumerate(self._pool):
                if cand.shape == shape and storage(cand) is np and cand.dtype == dt:
                    return self._pool.pop(i)
        return np.empty(shape, dtype=dt)

    def copy(self, plane):
        from mars_isp.image import Image
        packed = isinstance(plane, Image)
        buf = self.acquire(tuple(plane.shape), dtype=plane.dtype, as_image=packed)
        if packed:
            buf.buffer.cast("B")[:] = plane.buffer.cast("B")
        else:
            import numpy as np
            np.copyto(buf, plane)
        return buf

    def release(self, plane) -> None:
        if plane is None or getattr(plane, "ndim", 0) not in (2, 3) or not plane.flags.c_contiguous or not plane.flags.writeable:
            return
        with self._lock:
            if len(self._pool) < self._max_planes:
                self._pool.append(plane)


_DEFAULT_POOL = PlanePool()


def acquire_stream_plane(shape: tuple[int, int], *, as_image=None):
    """Acquire a 2D uint8 Bayer plane from the default pool."""
    return _DEFAULT_POOL.acquire(shape, as_image=as_image)


def copy_stream_plane(plane):
    """Copy a 2D uint8 Bayer plane into a buffer from the default pool."""
    return _DEFAULT_POOL.copy(plane)


def release_stream_plane(plane) -> None:
    """Return a 2D uint8 Bayer plane to the default pool."""
    _DEFAULT_POOL.release(plane)


class LatestFramePipeline:
    """Bounded live encoding with latest-result delivery and no startup prefill."""

    def __init__(self, encode, write, workers: int = 3, *, close_timeout: float = 3.0):
        self._encode, self._write = encode, write
        self._close_timeout = float(close_timeout)
        self._slots = threading.BoundedSemaphore(workers)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mars-jpeg")
        self._condition = threading.Condition()
        self._ready = None
        self._sequence = 0
        self._completed = -1
        self._error = None
        self._stopped = False
        self._writer = threading.Thread(target=self._deliver, name="mars-output", daemon=True)
        self._writer.start()

    def check(self):
        with self._condition:
            if self._error is not None:
                raise self._error

    def submit(self, frame, metadata=None) -> bool:
        self.check()
        if not self._slots.acquire(blocking=False):
            return False
        with self._condition:
            if self._stopped:
                self._slots.release()
                return False
            self._sequence += 1
            seq = self._sequence
        try:
            future = self._pool.submit(self._encode, frame)
        except BaseException:
            self._slots.release()
            raise

        def done(result):
            try:
                encoded = result.result()
                with self._condition:
                    if not self._stopped and seq > self._completed:
                        self._completed = seq
                        self._ready = (encoded, metadata)
                        self._condition.notify()
            except BaseException as exc:
                with self._condition:
                    self._error = exc
                    self._condition.notify()
            finally:
                self._slots.release()

        future.add_done_callback(done)
        return True

    def _deliver(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._ready is not None or self._stopped or self._error)
                if self._stopped or self._error:
                    return
                encoded, metadata = self._ready
                self._ready = None
            try:
                self._write(encoded, metadata)
            except BaseException as exc:
                with self._condition:
                    self._error = exc
                return

    def close(self, timeout: float | None = None):
        with self._condition:
            self._stopped = True
            self._ready = None
            self._condition.notify_all()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._writer.join(timeout=self._close_timeout if timeout is None else float(timeout))

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
