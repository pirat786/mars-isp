"""Windows USB3 Vision через GenTL (Harvesters), без gi/Aravis.

SSH на Pi этот модуль не использует. Локальный захват на ПК: iDatum/MVS .cti.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Optional

_LOG_FN = None


def set_log_fn(fn) -> None:
    """Set optional logging callback ``fn(msg, ms=None)`` for GenTL diagnostics."""
    global _LOG_FN
    _LOG_FN = fn


def tlog(msg: str, ms: float | None = None) -> None:
    if _LOG_FN is not None:
        _LOG_FN(msg, ms)


class BufferStatus:
    SUCCESS = 0


class GentlBuffer:
    def __init__(self, data: bytes, width: int, height: int, padding: int = 0, preview_rgb=None, preview_roi=None):
        self._data = data
        self._width = int(width)
        self._height = int(height)
        self._padding = int(padding)
        self.preview_rgb = preview_rgb
        self.preview_roi = preview_roi

    def get_data(self):
        return self._data

    def get_image_width(self) -> int:
        if self.preview_rgb is not None:
            return int(self.preview_rgb.shape[1])
        return self._width

    def get_image_height(self) -> int:
        if self.preview_rgb is not None:
            return int(self.preview_rgb.shape[0])
        return self._height

    def get_image_padding(self) -> int:
        return self._padding

    def get_data_size(self) -> int:
        if self.preview_rgb is not None:
            return int(self.preview_rgb.nbytes)
        return len(self._data)

    def get_status(self):
        return BufferStatus.SUCCESS


class GentlStream:
    def __init__(self, camera: "GentlCamera"):
        self._camera = camera

    def push_buffer(self, _buf) -> None:
        return None

    def timeout_pop_buffer(self, timeout_us: int):
        return self._camera.fetch_buffer(max(timeout_us / 1_000_000.0, 0.05))

    def try_pop_buffer(self):
        return self._camera.fetch_buffer(0.0)


class GentlCamera:
    def __init__(self, acquirer, ident: str):
        self._ia = acquirer
        self._ident = ident
        self._nm = acquirer.remote_device.node_map
        self.preview_fn = None
        self._mars_acq = False

    def _node(self, name: str):
        nm = self._nm
        try:
            return getattr(nm, name)
        except Exception:
            pass
        try:
            return nm.get_node(name)
        except Exception as exc:
            raise AttributeError(name) from exc

    def set_string(self, feature: str, value: str) -> None:
        self._node(feature).value = value

    def get_string(self, feature: str) -> str:
        return str(self._node(feature).value)

    def set_boolean(self, feature: str, value: bool) -> None:
        self._node(feature).value = bool(value)

    def get_boolean(self, feature: str) -> bool:
        return bool(self._node(feature).value)

    def set_float(self, feature: str, value: float) -> None:
        self._node(feature).value = float(value)

    def get_float(self, feature: str) -> float:
        return float(self._node(feature).value)

    def set_integer(self, feature: str, value: int) -> None:
        self._node(feature).value = int(value)

    def get_integer(self, feature: str) -> int:
        return int(self._node(feature).value)

    def execute_command(self, name: str) -> None:
        node = self._node(name)
        if hasattr(node, "execute"):
            node.execute()
        else:
            node.value = True

    def get_device(self):
        return self

    def software_trigger(self) -> None:
        self.execute_command("TriggerSoftware")

    def get_width(self) -> int:
        return int(self._node("Width").value)

    def get_height(self) -> int:
        return int(self._node("Height").value)

    def get_sensor_size(self):
        try:
            return int(self._node("WidthMax").value), int(self._node("HeightMax").value)
        except Exception:
            return self.get_width(), self.get_height()

    def get_width_bounds(self):
        node = self._node("Width")
        return int(getattr(node, "min", 1)), int(getattr(node, "max", self.get_width()))

    def get_height_bounds(self):
        node = self._node("Height")
        return int(getattr(node, "min", 1)), int(getattr(node, "max", self.get_height()))

    def set_region(self, x: int, y: int, w: int, h: int) -> None:
        try:
            self._node("OffsetX").value = int(x)
            self._node("OffsetY").value = int(y)
        except AttributeError:
            pass
        self._node("Width").value = int(w)
        self._node("Height").value = int(h)

    def set_binning(self, hx: int, vy: int) -> None:
        self._node("BinningHorizontal").value = int(hx)
        self._node("BinningVertical").value = int(vy)

    def get_payload(self) -> int:
        return max(self.get_width() * self.get_height() * 2, 1)

    def create_stream(self, *_args):
        return GentlStream(self)

    def start_acquisition(self) -> None:
        if getattr(self, "_mars_acq", False):
            tlog("gentl: ia.start already on")
            return
        ia = self._ia
        if hasattr(ia, "num_buffers"):
            try:
                ia.num_buffers = max(int(getattr(ia, "num_buffers", 8) or 8), 8)
            except Exception:
                pass
        try:
            ia.timeout_period_on_update_event_data_call = 5
            # 0.2 держало событийный поток harvesters в долгих ожиданиях с GIL:
            # на живой Mars стрим 8.8 → 11.7 к/с при 0.01 (замер 2026-09-24).
            ia.timeout_period_on_client_fetch_call = 0.01
        except Exception:
            pass
        t0 = time.perf_counter()
        if hasattr(ia, "start"):
            try:
                ia.start(run_as_thread=True)
            except TypeError:
                ia.start()
        else:
            try:
                ia.start_acquisition(run_in_background=True)
            except TypeError:
                ia.start_acquisition()
        self._mars_acq = True
        tlog("gentl: ia.start thread=on", (time.perf_counter() - t0) * 1000)

    def stop_acquisition(self) -> None:
        self._mars_acq = False
        ia = self._ia
        if ia is None:
            return
        try:
            if hasattr(ia, "stop"):
                ia.stop()
            else:
                ia.stop_acquisition()
        except Exception:
            pass

    def close(self) -> None:
        """Отдать USB3 Vision устройство. Иначе следующий снимок: already in use."""
        self.stop_acquisition()
        ia = self._ia
        self._ia = None
        if GentlAravis._live_camera is self:
            GentlAravis._live_camera = None
        _destroy_acquirer(ia)

    def fetch_buffer(self, timeout_s: float) -> Optional[GentlBuffer]:
        ia = self._ia
        nowait = timeout_s is not None and float(timeout_s) <= 0
        wait_s = 0.0 if nowait else fetch_timeout_s(timeout_s)
        holder = None
        t0 = time.perf_counter()
        try:
            holder = _fetch_holder(ia, wait_s, nowait)
        except Exception as exc:
            tlog(f"gentl: fetch err {exc}")
            return None
        if holder is None:
            return None
        try:
            if getattr(self, "latest_only", False):
                # Discard SDK holders before copying/debayering stale images.
                for _ in range(8):
                    newer = _try_fetch_nowait(ia)
                    if newer is None:
                        break
                    _release_holder(holder)
                    holder = newer
            buffer = holder
            if buffer is None or not hasattr(buffer, "payload"):
                return None
            comp = buffer.payload.components[0]
            width = int(comp.width)
            height = int(comp.height)
            padding = int(getattr(comp, "x_padding", 0) or 0)
            raw = comp.data
            t_copy = time.perf_counter()
            preview_fn = getattr(self, "preview_fn", None)
            if preview_fn is not None:
                try:
                    res = preview_fn(raw, width, height, padding)
                    if isinstance(res, tuple):
                        rgb, preview_roi = res
                    else:
                        rgb, preview_roi = res, None
                    copy_ms = (time.perf_counter() - t_copy) * 1000
                    wait_ms = (time.perf_counter() - t0) * 1000
                    nbytes = int(getattr(rgb, "nbytes", 0) or 0)
                    if wait_ms >= 250 or copy_ms >= 80:
                        tlog(
                            f"gentl: fetch {width}x{height} → preview {nbytes}B "
                            f"wait={wait_ms:.0f} copy={copy_ms:.0f}"
                        )
                    return GentlBuffer(b"", width, height, 0, preview_rgb=rgb, preview_roi=preview_roi)
                except Exception as exc:
                    tlog(f"gentl: preview_fn {exc}")
            data = raw.tobytes() if hasattr(raw, "tobytes") else bytes(raw)
            copy_ms = (time.perf_counter() - t_copy) * 1000
            wait_ms = (time.perf_counter() - t0) * 1000
            if wait_ms >= 250 or copy_ms >= 80:
                tlog(
                    f"gentl: fetch {width}x{height} {len(data)}B "
                    f"wait={wait_ms:.0f} copy={copy_ms:.0f}"
                )
            return GentlBuffer(data, width, height, padding)
        finally:
            _release_holder(holder)


class _CameraFactory:
    @staticmethod
    def new(ident: str) -> GentlCamera:
        return GentlAravis.open_camera(ident)


class _BufferFactory:
    @staticmethod
    def new_allocate(_payload: int) -> GentlBuffer:
        return GentlBuffer(b"", 0, 0)


class GentlAravis:
    """Дак-тайп модуля Aravis для mars_payload."""

    BufferStatus = BufferStatus
    Buffer = _BufferFactory
    Camera = _CameraFactory
    _harvester = None
    _ids: list[str] = []
    _ids_at: float = 0.0
    _cti: list[str] = []
    _live_camera = None

    @classmethod
    def update_device_list(cls, force: bool = False) -> None:
        h = cls._ensure()
        now = time.perf_counter()
        cached = getattr(cls, "_ids_at", 0.0)
        if (
            not force
            and cls._ids
            and cached
            and (now - cached) < 45.0
        ):
            tlog(f"gentl: update cache n={len(cls._ids)}")
            return
        t0 = time.perf_counter()
        h.update()
        ids = []
        for info in list(h.device_info_list):
            ids.append(_ident_from_info(info))
        cls._ids = ids
        cls._ids_at = time.perf_counter()
        tlog(f"gentl: update n={len(ids)}", (time.perf_counter() - t0) * 1000)

    @classmethod
    def release_all(cls) -> None:
        cam = cls._live_camera
        cls._live_camera = None
        if cam is not None:
            cam.close()

    @classmethod
    def get_n_devices(cls) -> int:
        return len(cls._ids)

    @classmethod
    def get_device_id(cls, index: int) -> str:
        return cls._ids[int(index)]

    @classmethod
    def open_camera(cls, ident: str) -> GentlCamera:
        h = cls._ensure()
        if not cls._ids:
            cls.update_device_list()
        index = 0
        for i, item in enumerate(cls._ids):
            if item == ident or ident in item:
                index = i
                break
        cls.release_all()
        t0 = time.perf_counter()
        ia = _create_acquirer(h, index)
        tlog(f"gentl: create ia idx={index}", (time.perf_counter() - t0) * 1000)
        camera = GentlCamera(ia, ident)
        cls._live_camera = camera
        return camera

    @classmethod
    def _ensure(cls):
        if cls._harvester is not None:
            return cls._harvester
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        try:
            from harvesters.core import Harvester
        except ImportError as exc:
            raise RuntimeError("pip install harvesters") from exc
        tlog("gentl: import harvesters", (time.perf_counter() - t0) * 1000)
        h = Harvester()
        added = []
        t0 = time.perf_counter()
        cti_list = discover_cti_files()
        tlog(f"gentl: discover_cti n={len(cti_list)}", (time.perf_counter() - t0) * 1000)
        for path in cti_list:
            t0 = time.perf_counter()
            try:
                h.add_file(path)
                added.append(path)
                tlog(f"gentl: add_file {os.path.basename(path)}", (time.perf_counter() - t0) * 1000)
            except Exception as exc:
                tlog(f"gentl: skip {os.path.basename(path)}: {exc}", (time.perf_counter() - t0) * 1000)
                continue
        if not added:
            raise RuntimeError(
                "No USB3 GenTL .cti found. Install iCentral/iDatum/MVS SDK "
                "and/or set GENICAM_GENTL64_PATH."
            )
        cls._harvester = h
        cls._cti = added
        tlog("gentl: ready " + "; ".join(added[:4]), (time.perf_counter() - t_all) * 1000)
        return h


def _ident_from_info(info) -> str:
    bits = []
    for attr in ("vendor", "model", "serial_number", "display_name", "id_"):
        try:
            val = getattr(info, attr)
            if callable(val):
                val = val()
            text = str(val or "").strip()
        except Exception:
            text = ""
        if text and text not in bits:
            bits.append(text)
    return "-".join(bits) if bits else "gentl-device"


def _create_acquirer_once(harvester, index: int):
    try:
        return harvester.create(index)
    except TypeError:
        pass
    try:
        return harvester.create_image_acquirer(list_index=index)
    except Exception:
        return harvester.create_image_acquirer(index)


def _create_acquirer(harvester, index: int):
    try:
        return _create_acquirer_once(harvester, index)
    except Exception as exc:
        text = str(exc).lower()
        if "already in use" not in text and "-1004" not in str(exc):
            raise
        tlog(f"gentl: device busy, release and retry ({exc})")
        GentlAravis.release_all()
        time.sleep(0.25)
        return _create_acquirer_once(harvester, index)


def _destroy_acquirer(ia) -> None:
    if ia is None:
        return
    try:
        if hasattr(ia, "stop"):
            ia.stop()
        elif hasattr(ia, "stop_acquisition"):
            ia.stop_acquisition()
    except Exception:
        pass
    destroyed = False
    for name in ("destroy", "destroy_image_acquirer"):
        fn = getattr(ia, name, None)
        if not callable(fn):
            continue
        try:
            fn()
            destroyed = True
            break
        except Exception as exc:
            tlog(f"gentl: {name} {exc}")
    if destroyed:
        tlog("gentl: ia.destroy")
    try:
        import gc

        gc.collect()
    except Exception:
        pass


def fetch_timeout_s(timeout_s: float) -> float:
    """Harvesters при timeout<=0 ждёт вечно. try-pop = 1 мс."""
    if timeout_s is None or float(timeout_s) <= 0:
        return 0.001
    return float(timeout_s)


def _event_thread_running(ia) -> bool:
    thread = getattr(ia, "_event_new_buffer_thread", None)
    try:
        return bool(thread is not None and thread.is_running())
    except Exception:
        return False


def _try_fetch_nowait(ia):
    """Не блокировать: очередь Harvesters или try_fetch(1 мс)."""
    if _event_thread_running(ia) and hasattr(ia, "_try_fetch_from_queue"):
        try:
            return ia._try_fetch_from_queue(is_raw=False)
        except Exception:
            return None
    if hasattr(ia, "try_fetch"):
        try:
            return ia.try_fetch(timeout=0.001)
        except Exception:
            return None
    return None


def _fetch_holder(ia, wait_s: float, nowait: bool):
    """Взять буфер. При фоновом потоке — только очередь, иначе try_fetch(timeout)."""
    if nowait:
        return _try_fetch_nowait(ia)
    if _event_thread_running(ia):
        deadline = time.perf_counter() + float(wait_s)
        while True:
            holder = _try_fetch_nowait(ia)
            if holder is not None:
                return holder
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.002)
    if hasattr(ia, "try_fetch"):
        return ia.try_fetch(timeout=float(wait_s))
    if hasattr(ia, "fetch"):
        return ia.fetch(timeout=float(wait_s))
    return None


def _release_holder(holder) -> None:
    if holder is None:
        return
    try:
        if hasattr(holder, "queue"):
            holder.queue()
            return
    except Exception as exc:
        tlog(f"gentl: queue failed: {exc}")
    try:
        if hasattr(holder, "__exit__"):
            holder.__exit__(None, None, None)
    except Exception:
        pass


def _env_cti_dirs() -> list[str]:
    dirs = []
    keys = ("GENICAM_GENTL64_PATH",) if sys.maxsize > 2**32 else ("GENICAM_GENTL32_PATH",)
    for key in keys:
        raw = os.environ.get(key) or ""
        for part in raw.split(os.pathsep):
            part = part.strip().rstrip(";").strip()
            if part:
                dirs.append(part)
    return dirs


_KNOWN_CTI_DIRS = (
    r"C:\Program Files\iCentral\iCentral\Runtime\x64",
    r"C:\Program Files (x86)\iCentral\iCentral\Runtime\Win32",
    r"C:\Program Files\iDatum\Runtime\Win64_x64",
    r"C:\Program Files (x86)\iDatum\Runtime\Win32_i86",
    r"C:\Program Files\MVS\Development\Runtime\x64",
    r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win32_i86",
)

_CTI_MEMO: Optional[list[str]] = None
_EXTRA_CTI_DIRS: list[str] = []


def register_cti_dirs(*dirs: str) -> None:
    """Register additional GenTL .cti search directories and clear the in-memory memo."""
    global _CTI_MEMO
    changed = False
    for d in dirs:
        if d and d not in _EXTRA_CTI_DIRS:
            _EXTRA_CTI_DIRS.append(d)
            changed = True
    if changed:
        _CTI_MEMO = None


def _cti_cache_file() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TMPDIR") or os.environ.get("TMP") or "/tmp"
    return os.path.join(base, "mars_isp_u3v_cti.txt")


def _legacy_cti_cache_file() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TMPDIR") or os.environ.get("TMP") or "/tmp"
    return os.path.join(base, "call_camera_u3v_cti.txt")


def _is_usb_cti(path: str) -> bool:
    name = os.path.basename(path).lower()
    return "u3v" in name or "usb" in name


def _is_32bit_cti_path(path: str) -> bool:
    n = path.replace("/", "\\").lower()
    return "\\win32" in n or "win32_i86" in n


def prefer_usb_cti(paths: list[str]) -> list[str]:
    """GigE/CXP .cti сканируют сеть и сильно тормозят поиск USB-камеры."""
    usb = [p for p in paths if _is_usb_cti(p)]
    chosen = usb if usb else list(paths)
    if sys.maxsize > 2**32:
        x64 = [p for p in chosen if not _is_32bit_cti_path(p)]
        if x64:
            return x64
    return chosen


def _add_cti(path: str, found: list[str], seen: set) -> None:
    key = os.path.normcase(os.path.abspath(path))
    if key in seen:
        return
    seen.add(key)
    found.append(path)


def _collect_cti_in_dir(folder: str, found: list[str], seen: set) -> None:
    """Только этот каталог, без обхода всего Program Files."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if name.lower().endswith(".cti"):
            _add_cti(os.path.join(folder, name), found, seen)


def _load_cti_cache() -> list[str]:
    for path in (_cti_cache_file(), _legacy_cti_cache_file()):
        try:
            with open(path, encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
        except OSError:
            continue
        existing = [p for p in lines if os.path.isfile(p)]
        if not existing:
            continue
        filtered = prefer_usb_cti(existing)
        if filtered != existing or path != _cti_cache_file():
            _save_cti_cache(filtered)
        return filtered
    return []


def _save_cti_cache(paths: list[str]) -> None:
    if not paths:
        return
    try:
        with open(_cti_cache_file(), "w", encoding="utf-8") as fh:
            fh.write("\n".join(paths) + "\n")
    except OSError:
        pass


def discover_cti_files(*, extra_dirs: list[str] | tuple[str, ...] | None = None, reset_cache: bool = False) -> list[str]:
    """USB3/U3V GenTL producer. Без walk по Program Files и без GigE .cti."""
    global _CTI_MEMO
    if reset_cache:
        _CTI_MEMO = None
    if _CTI_MEMO is not None and not extra_dirs:
        return list(_CTI_MEMO)
    if not reset_cache and not extra_dirs and not _EXTRA_CTI_DIRS:
        cached = _load_cti_cache()
        if cached:
            _CTI_MEMO = cached
            return list(cached)

    found: list[str] = []
    seen: set = set()
    roots = list(_env_cti_dirs()) + list(extra_dirs or ()) + list(_EXTRA_CTI_DIRS) + list(_KNOWN_CTI_DIRS)
    for root in roots:
        if not root:
            continue
        if os.path.isfile(root) and root.lower().endswith(".cti"):
            _add_cti(root, found, seen)
            continue
        if os.path.isdir(root):
            _collect_cti_in_dir(root, found, seen)

    found = prefer_usb_cti(found)
    found.sort(key=lambda p: os.path.basename(p).lower())
    _CTI_MEMO = found
    _save_cti_cache(found)
    return list(found)
