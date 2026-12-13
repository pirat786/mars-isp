"""Declarative, key-dispatched ISP pipeline for mars_isp."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from ctypes import c_float
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from math import isfinite
from threading import Lock
from time import perf_counter_ns
from typing import Any, Callable

from mars_isp._buffers import storage
from mars_isp.image import Image, _Buffer, _DType
from mars_isp import ops
from mars_isp.ops.color import _flip_owned, _packed_finish, _malvar_grid, _malvar_finish
from ._memory import MIB, inplace_flip, inplace_pair, malvar_step, memory_plan, planned_threads

_IDENTITY_CCM = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

DEMOSAIC_METHODS: dict[str, str] = {
    "ea": "Edge-aware 3x3 (fast)",
    "malvar5x5": "Malvar-He-Cutler 5x5",
    "rcd": "Ratio-Corrected Demosaicing",
    "ahd": "Adaptive Homogeneity-Directed",
}


@lru_cache(maxsize=8)
def _raw_table(dtype, out_dtype, white_level):
    """Match NumPy float32 multiplication and rint, including halfway values."""
    count = 1 << (8 * dtype.itemsize)
    maximum = (1 << (8 * out_dtype.itemsize)) - 1
    gain = c_float(maximum / max(white_level, 1.0)).value
    table = _Buffer((count,), out_dtype)
    values = table.buffer
    for i in range(count):
        value = round(c_float(i * gain).value)
        if value >= maximum:
            # A RAW10/12 signal usually saturates far below the uint16 limit.
            tail = values[i:].cast("B")
            tail[:] = b"\xff" * tail.nbytes
            break
        values[i] = value
    return table


def _step_hotpix(work, pipe: IspPipeline, _wl: float):
    res = ops.hotpix_cfa(work, sigma=float(pipe.hotpix_sigma))
    return res if res is not None else work


def _step_dpc(work, pipe: IspPipeline, wl: float, ws: IspWorkspace | None = None, *, keep_u8=False):
    buffers = storage(work)
    direct = work.dtype == buffers.dtype("uint16") or (keep_u8 and work.dtype == buffers.dtype("uint8"))
    buf = ws._get_raw(work.shape, work.dtype) if direct and ws is not None else None
    res = ops.correct_defect_pixels(
        work, wl, pipe.defect_map,
        abs_thr_10bit=float(pipe.dpc_abs_thr), rel_thr=float(pipe.dpc_rel_thr),
        keep_u16=True, keep_u8=keep_u8, out=buf,
    )
    return res[0] if res is not None else work


def _step_bayer_nr(work, pipe: IspPipeline, wl: float):
    if pipe.bayer_nr_strength == 0:
        return work
    res = ops.denoise_bayer(work, strength=float(pipe.bayer_nr_strength), white_level=wl,
                            radius=pipe.bayer_nr_radius, tile_size=pipe.tile_size,
                            memory_limit_mb=pipe.memory_limit_mb)
    return res if res is not None else work


def _step_lsc_mesh(work, pipe: IspPipeline, _wl: float):
    if pipe.lsc_mesh_data is None:
        return work
    res = ops.lsc_mesh(work, pipe.lsc_mesh_data)
    return res if res is not None else work


def _step_black_level(work, pipe: IspPipeline, wl: float):
    if pipe.black_level_pct <= 0.0:
        return work
    res = ops.black_level(work, float(pipe.black_level_pct), wl)
    return res if res is not None else work


def _get_post_buf(ws: IspWorkspace | None, out):
    buf = ws._get_post(out.shape, out.dtype) if ws is not None else None
    return ws._get_out(out.shape, out.dtype) if buf is out else buf


def _step_chroma_nr(out, pipe: IspPipeline, ws: IspWorkspace | None = None):
    res = ops.denoise_chroma(
        out,
        strength=int(pipe.chroma_nr_strength),
        gray_floor=pipe.chroma_gray_floor,
        gray_y_lo=float(pipe.chroma_gray_y_lo),
        gray_y_span=float(pipe.chroma_gray_y_span),
        out=_get_post_buf(ws, out),
    )
    return res if res is not None else out


def _step_defringe(out, pipe: IspPipeline):
    kw = dict(pipe.defringe_params) if pipe.defringe_params else {}
    res = ops.defringe(out, strength=float(pipe.defringe_strength), **kw)
    return res if res is not None else out


def _step_sharpen_y(out, pipe: IspPipeline):
    res = ops.sharpen_y(out, amount=float(pipe.sharpen_amount), spike_thresh=float(pipe.sharpen_spike_thresh),
                        radius=pipe.sharpen_radius, threshold=pipe.sharpen_threshold,
                        tile_size=pipe.tile_size, memory_limit_mb=pipe.memory_limit_mb)
    return res if res is not None else out


def _step_mask_ring(out, pipe: IspPipeline):
    if pipe.ring_mask is None:
        return out
    res = ops.mask_ring(out, *pipe.ring_mask)
    return res if res is not None else out


def _step_flip(out, pipe: IspPipeline, ws: IspWorkspace | None = None):
    if not (pipe.hflip or pipe.vflip):
        return out
    if inplace_flip(pipe):
        return _flip_owned(out, pipe.hflip, pipe.vflip)
    res = ops.flip_rgb(out, hflip=pipe.hflip, vflip=pipe.vflip, out=_get_post_buf(ws, out))
    return res if res is not None else out


RAW_STEPS: dict[str, Callable[[Any, IspPipeline, float], Any]] = {
    "hotpix": _step_hotpix,
    "dpc": _step_dpc,
    "bayer_nr": _step_bayer_nr,
    "lsc_mesh": _step_lsc_mesh,
    "black_level": _step_black_level,
}

POST_STEPS: dict[str, Callable[[Any, IspPipeline], Any]] = {
    "chroma_nr": _step_chroma_nr,
    "defringe": _step_defringe,
    "sharpen_y": _step_sharpen_y,
    "mask_ring": _step_mask_ring,
    "flip": _step_flip,
}

_DIRECT_OPS: dict[str, Callable[..., Any]] = {
    "black_level": ops.black_level,
    "hotpix": ops.hotpix_cfa,
    "dpc": ops.correct_defect_pixels,
    "bayer_nr": ops.denoise_bayer,
    "lsc_mesh": ops.lsc_mesh,
    "demosaic": ops.demosaic,
    "chroma_nr": ops.denoise_chroma,
    "defringe": ops.defringe,
    "sharpen_y": ops.sharpen_y,
    "mask_ring": ops.mask_ring,
    "radial_shade": ops.radial_shade,
    "flip": ops.flip_rgb,
    "neutralize_clipped": ops.neutralize_clipped,
    "frame_stats": ops.frame_stats,
    "remap": ops.remap,
    "polar_unwrap": ops.polar_unwrap,
    "resize": ops.resize,
    "rotate": ops.rotate,
    "blend_feather": ops.blend_feather,
    "gaussian_blur": ops.gaussian_blur,
    "sobel": ops.sobel,
    "erode": ops.erode,
    "dilate": ops.dilate,
    "richardson_lucy": ops.richardson_lucy,
    "noise_sigma": ops.noise_sigma,
}


class IspWorkspace:
    """Reusable frame buffers for sequential IspPipeline calls on one thread."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._raw: Any = None
        self._demosaic: Any = None
        self._out: Any = None
        self._post: Any = None
        self._budget_key = None

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("IspWorkspace is already in use. Use one workspace per active frame.")
        try:
            yield
        finally:
            self._lock.release()

    def _clear(self):
        self._raw = self._demosaic = self._out = self._post = None
        self._budget_key = None

    def reset(self):
        """Drop cached buffers. Existing references held by the caller remain valid."""
        with self._exclusive():
            self._clear()

    def buffer_bytes(self):
        """Return retained image bytes per slot, excluding native scratch and caller buffers."""
        with self._exclusive():
            return {key: 0 if buf is None else int(buf.nbytes)
                    for key, buf in (("raw", self._raw), ("demosaic", self._demosaic),
                                     ("out", self._out), ("post", self._post))}

    @staticmethod
    def _alloc_or_reuse(buf: Any, shape: tuple[int, ...], dtype: Any):
        buffers = storage(dtype)

        if (
            buf is None
            or isinstance(buf, Image) != isinstance(dtype, _DType)
            or buf.shape != shape
            or buf.dtype != dtype
            or not buf.flags.c_contiguous
            or not buf.flags.writeable
        ):
            return buffers.empty(shape, dtype=dtype)
        return buf

    def get_raw(self, shape: tuple[int, ...], dtype: Any):
        with self._exclusive():
            return self._get_raw(shape, dtype)

    def _get_raw(self, shape, dtype):
        self._raw = self._alloc_or_reuse(self._raw, shape, dtype)
        return self._raw

    def get_demosaic(self, shape: tuple[int, ...], dtype: Any):
        with self._exclusive():
            return self._get_demosaic(shape, dtype)

    def _get_demosaic(self, shape, dtype):
        self._demosaic = self._alloc_or_reuse(self._demosaic, shape, dtype)
        return self._demosaic

    def get_out(self, shape: tuple[int, ...], dtype: Any):
        with self._exclusive():
            return self._get_out(shape, dtype)

    def _get_out(self, shape, dtype):
        self._out = self._alloc_or_reuse(self._out, shape, dtype)
        return self._out

    def get_post(self, shape: tuple[int, ...], dtype: Any):
        with self._exclusive():
            return self._get_post(shape, dtype)

    def _get_post(self, shape, dtype):
        self._post = self._alloc_or_reuse(self._post, shape, dtype)
        return self._post


def available_steps() -> dict[str, tuple[str, ...]]:
    """Return available step keys grouped by stage."""
    return {
        "raw": tuple(RAW_STEPS),
        "demosaic": tuple(DEMOSAIC_METHODS),
        "post": tuple(POST_STEPS),
        "direct": tuple(_DIRECT_OPS),
    }


def apply_step(buf: Any, key: str, **params: Any) -> Any:
    """Dispatch a single ISP operation by string key."""
    fn = _DIRECT_OPS.get(key)
    if fn is None:
        raise ValueError(f"Unknown ISP step {key!r}; expected one of {tuple(_DIRECT_OPS)}")
    return fn(buf, **params)


@dataclass
class IspPipeline:
    """Configurable Bayer -> RGB ISP pipeline with key-dispatched stages."""

    raw_steps: tuple[str, ...] = ("dpc",)
    demosaic: str = "malvar5x5"
    raw_only: bool = False

    # Bayer step parameters
    hotpix_sigma: float = 6.0
    dpc_abs_thr: float = 12.0
    dpc_rel_thr: float = 0.30
    defect_map: Any = None
    bayer_nr_strength: float = 1.0
    lsc_mesh_data: Any = None
    black_level_pct: float = 0.0

    # Tone / Color
    awb: str | tuple[float, float, float] | None = "auto"
    ring: tuple[float, float] = (0.32, 0.78)
    chroma_max: float = 0.22
    target_med: float = 0.16
    ccm: Any = field(default_factory=lambda: _IDENTITY_CCM)
    use_ccm: bool = True
    highlight_threshold: float = 0.70
    do_neutralize_clipped: bool = False
    lift: float | None = None
    gamma: float = 1.0
    shoulder: float = 0.0
    shade: tuple[float, ...] | None = None
    wb_floor: float = 0.02
    wb_ceil: float = 0.90
    wb_gain_min: float = 0.01
    wb_gain_max: float = 4.0
    lift_max: float = 3.5
    lift_deadband: float = 1.05
    green_clip_frac: float = 0.98
    out16: bool = False

    # Post-sRGB steps
    post_steps: tuple[str, ...] = ("chroma_nr", "defringe")
    chroma_nr_strength: int = 4
    chroma_gray_floor: bool = True
    chroma_gray_y_lo: float = 12.0
    chroma_gray_y_span: float = 36.0
    defringe_strength: float = 0.85
    defringe_params: dict[str, float] | None = None
    sharpen_amount: float = 0.25
    sharpen_spike_thresh: float = 6.0
    ring_mask: tuple[float, float, float, float] | None = None
    hflip: bool = False
    vflip: bool = False

    # Optional user hooks
    linear_hook: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)
    post_hook: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)

    exposure_ev: float = 0.0
    wb_luma_floor: float = 0.004
    wb_target_samples: int = 80_000
    bayer_nr_radius: int = 2
    sharpen_radius: int = 1
    sharpen_threshold: float = 0.0
    tile_size: int = 0
    memory_limit_mb: int = 0
    fuse_color: bool = True
    fuse_demosaic: bool = True
    inplace_post: bool = True

    def _exposure_factor(self) -> float:
        ev = float(self.exposure_ev)
        if not -150 < ev < 128:
            raise ValueError("exposure_ev must give a positive finite float32 multiplier")
        factor = 2.0 ** ev
        if not isfinite(c_float(factor).value):
            raise ValueError("Exposure multiplier exceeds float32 range")
        return factor

    def __post_init__(self) -> None:
        self._exposure_factor()
        for step in self.raw_steps:
            if step not in RAW_STEPS:
                raise ValueError(f"Unknown raw_step {step!r}; expected one of {tuple(RAW_STEPS)}")
        if self.demosaic not in DEMOSAIC_METHODS:
            raise ValueError(f"Unknown demosaic {self.demosaic!r}; expected one of {tuple(DEMOSAIC_METHODS)}")
        for step in self.post_steps:
            if step not in POST_STEPS:
                raise ValueError(f"Unknown post_step {step!r}; expected one of {tuple(POST_STEPS)}")

    @classmethod
    def fisheye(cls, **overrides: Any) -> IspPipeline:
        """Create a pipeline configured for circular fisheye optics."""
        return cls(**overrides)

    @classmethod
    def standard(cls, **overrides: Any) -> IspPipeline:
        """Create a pipeline configured for full-frame rectilinear optics."""
        kw: dict[str, Any] = {"ring": (0.0, 1.0), "post_steps": ("chroma_nr",)}
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("linear_hook", None)
        d.pop("post_hook", None)
        d.pop("defect_map", None)
        d.pop("lsc_mesh_data", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IspPipeline:
        kw = dict(data)
        for key in ("raw_steps", "post_steps", "ring", "shade", "ring_mask"):
            if key in kw and isinstance(kw[key], list):
                kw[key] = tuple(kw[key])
        return cls(**{k: v for k, v in kw.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        parts = list(self.raw_steps)
        if self.black_level_pct > 0 and "black_level" not in parts:
            parts.append("black")
        parts.append(f"demosaic({self.demosaic})")
        if self.raw_only:
            parts.append("raw_rgb")
            return " -> ".join(parts)
        tone = ["awb" if self.awb else "no_wb"]
        if self.shade is not None:
            tone.append("shade")
        if self.use_ccm:
            tone.append("ccm")
        if self.exposure_ev:
            tone.append(f"exposure({self.exposure_ev:+g} EV)")
        tone.append("srgb")
        parts.append("+".join(tone))
        parts.extend(self.post_steps)
        return " -> ".join(parts)

    def run_stream(self, frames, pattern: str = "RGGB", white_level: float = 1023.0, *,
                   maps=None, normalize=None, workspace: IspWorkspace | None = None):
        """Lazily process one Bayer frame per request, then remap and/or normalize.

        A workspace may reuse the previous output on the next iteration.
        Copy results before retaining them when using a workspace. The caller
        owns the input iterator, its camera leases and any supplied maps.
        """
        from mars_isp.ops import remap, resize_normalize

        if maps is not None:
            mx, my = maps
            if mx.ndim != 2 or mx.shape != my.shape:
                raise ValueError("expected two matching coordinate planes")
        if normalize is not None:
            options = dict(normalize)
            if "width" not in options or "height" not in options:
                raise ValueError("normalization requires width and height")
        for raw in frames:
            rgb = self.run(raw, pattern, white_level, workspace=workspace)
            if maps is not None:
                rgb = remap(rgb, mx, my)
                if rgb is None:
                    raise ValueError("unable to remap ISP output")
            if normalize is not None:
                rgb = resize_normalize(rgb, **options)
            yield rgb

    def memory_plan(self, raw, white_level=1023.0, *, workspace=None):
        """Estimate live ISP image buffers, excluding caller inputs and external hooks."""
        return memory_plan(self, raw, float(white_level), workspace is not None)

    def run(self, raw: Any, pattern: str = "RGGB", white_level: float = 1023.0, *,
            workspace: IspWorkspace | None = None, timings=None):
        """Reserve the workspace before planning, modifying RAW or invoking hooks."""
        with workspace._exclusive() if workspace is not None else nullcontext():
            return self._run_checked(raw, pattern, white_level, workspace, timings)

    def _run_checked(self, raw, pattern, white_level, workspace, timings):
        if timings is not None:
            timings.clear()
        if not self.memory_limit_mb:
            if workspace is not None:
                workspace._budget_key = None
            return self._run(raw, pattern, white_level, workspace, timings)
        plan = self.memory_plan(raw, white_level, workspace=workspace)
        if not plan["fits"]:
            raise MemoryError(f"ISP {plan['peak_stage']} needs an estimated "
                              f"{plan['peak_bytes'] / MIB:.2f} MiB of image buffers, "
                              f"memory_limit_mb={self.memory_limit_mb}")
        if workspace is not None:
            # Drop stale buffers when geometry, output format or retained stages change.
            key = (type(raw), raw.shape, str(raw.dtype), white_level, self.out16, self.raw_only,
                   tuple(self.raw_steps), tuple(self.post_steps), plan["malvar_step"], self.inplace_post,
                   self.hflip, self.vflip, self.defringe_strength > 0, self.post_hook is not None)
            if workspace._budget_key != key:
                workspace._clear()
                workspace._budget_key = key
        selected = replace(self, tile_size=plan["tile_size"])
        with planned_threads(plan["threads"]):
            return selected._run(raw, pattern, white_level, workspace, timings)

    def _run(self, raw, pattern, white_level, workspace, timings):
        if timings is not None:
            last = perf_counter_ns()

        def mark(name):
            nonlocal last
            now = perf_counter_ns()
            timings[name] = timings.get(name, 0.) + (now-last)/1e6
            last = now

        buffers = storage(raw)

        native_buffer = isinstance(raw, Image)
        if native_buffer and (raw.ndim != 2 or raw.dtype not in ("uint8", "uint16")):
            raise ValueError("Expected uint8 or uint16 Bayer image")
        work = buffers.ascontiguousarray(raw)
        wl = float(white_level)

        for index, step in enumerate(self.raw_steps):
            if step == "dpc":
                # Preserve float intermediates expected by subsequent RAW operations.
                final_u8 = (index + 1 == len(self.raw_steps) and wl <= 255.5
                            and (self.black_level_pct <= 0 or "black_level" in self.raw_steps))
                work = _step_dpc(work, self, wl, workspace, keep_u8=final_u8)
            else:
                work = RAW_STEPS[step](work, self, wl)
            if timings is not None:
                mark("raw."+step)

        if self.black_level_pct > 0.0 and "black_level" not in self.raw_steps:
            work = _step_black_level(work, self, wl)
            if timings is not None:
                mark("raw.black_level")

        if work.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
            max_v = 255.0 if wl <= 255.5 else 65535.0
            if native_buffer:
                work_dem = ops.scale_clamp(work, hi=max_v, dtype="uint8" if wl <= 255.5 else "uint16", strict=True)
            else:
                work_dem = buffers.clip(buffers.rint(work), 0, int(max_v)).astype(buffers.uint8 if wl <= 255.5 else buffers.uint16)
        else:
            work_dem = work

        step = malvar_step(self, work_dem)
        if step:
            work_dem = buffers.require(work_dem, requirements=["C", "A"])
            rgb = _malvar_grid(work_dem, pattern, step)
            if timings is not None:
                mark("malvar_grid")
        else:
            dem_buf = workspace._get_demosaic((*work_dem.shape, 3), work_dem.dtype) if workspace is not None else None
            rgb = ops.demosaic(work_dem, pattern, out=dem_buf, method=self.demosaic)
            if timings is not None:
                mark("demosaic")
            if rgb is None:
                raise RuntimeError(f"mars_isp.demosaic unavailable for method={self.demosaic!r}")

            del dem_buf
            del work_dem
        del work
        if self.raw_only:
            out_dtype = buffers.uint16 if self.out16 else buffers.uint8
            table = _raw_table(_DType(str(rgb.dtype)), _DType("uint16" if self.out16 else "uint8"), wl)
            if not native_buffer:
                table = buffers.asarray(table)
            dest = workspace._get_out(rgb.shape, out_dtype) if workspace is not None else None
            out = ops.apply_lut(rgb, table, out=dest, strict=True)
            if timings is not None:
                mark("raw_lut")
            del rgb
            if self.ring_mask is not None and "mask_ring" in self.post_steps:
                out = _step_mask_ring(out, self)
                if timings is not None:
                    mark("post.mask_ring")
            if "flip" in self.post_steps:
                out = _step_flip(out, self, workspace)
                if timings is not None:
                    mark("post.flip")
            return out

        if native_buffer:
            matrix = tuple(self.ccm)
            if len(matrix) == 9:
                matrix = tuple(matrix[i:i + 3] for i in range(0, 9, 3))
            ccm_arr = buffers.ascontiguousarray(matrix, dtype=buffers.float32)
            if ccm_arr.shape != (3, 3):
                raise ValueError("Expected 3x3 CCM")
        else:
            ccm_arr = buffers.asarray(self.ccm, dtype=buffers.float32).reshape(3, 3)
        if isinstance(self.awb, (tuple, list)):
            gains_in = tuple(float(v) for v in self.awb[:3])
        elif self.awb in (None, "off", "none"):
            gains_in = (1.0, 1.0, 1.0)
        else:
            gains_in = None

        direct_u16 = rgb.dtype == buffers.dtype("uint16") and not self.do_neutralize_clipped
        packed = (self.linear_hook is None and not direct_u16 and self.fuse_color
                  and _packed_finish() is not None)
        if packed or (direct_u16 and self.linear_hook is None):
            rgb_in = rgb
        else:
            rgb_in = buffers.ascontiguousarray(rgb, dtype=buffers.float32)
            if self.linear_hook is not None:
                rgb_in = buffers.ascontiguousarray(self.linear_hook(rgb_in), dtype=buffers.float32)

        del rgb
        wb_lift = ops.auto_wb_lift(
            rgb_in, ccm_arr, wl,
            use_ccm=self.use_ccm, gains=gains_in,
            ring=self.ring, chroma_max=self.chroma_max, target_med=self.target_med,
            wb_floor=self.wb_floor, wb_ceil=self.wb_ceil,
            gain_min=self.wb_gain_min, gain_max=self.wb_gain_max,
            lift_max=self.lift_max, lift_deadband=self.lift_deadband,
            luma_floor=self.wb_luma_floor, target_samples=0xffffffff if step else self.wb_target_samples,
        )
        if wb_lift is not None:
            gains, auto_lift = wb_lift
        else:
            gains, auto_lift = (gains_in or (1.0, 1.0, 1.0)), 1.0
        if timings is not None:
            mark("awb_lift")

        fused_clip = packed and self.do_neutralize_clipped
        if self.do_neutralize_clipped and not fused_clip:
            ops.neutralize_clipped(rgb_in, wl, gains, green_frac=float(self.green_clip_frac))
            if timings is not None:
                mark("neutralize")

        lift_val = float(self.lift) if self.lift is not None else float(auto_lift)
        if self.exposure_ev:
            lift_val *= self._exposure_factor()
            if not isfinite(c_float(lift_val).value):
                raise ValueError("Combined lift and exposure exceed float32 range")
        lut = ops.srgb_lut(wl, gamma=float(self.gamma), shoulder=float(self.shoulder), out16=self.out16, native_buffer=native_buffer)
        out_dtype = buffers.uint16 if self.out16 else buffers.uint8
        shape = (*work_dem.shape, 3) if step else rgb_in.shape
        out_buf = workspace._get_out(shape, out_dtype) if workspace is not None else None
        if step:
            del rgb_in
            finish, inputs = _malvar_finish, (work_dem, pattern)
        else:
            finish, inputs = ops.finish_still_rgb, (rgb_in,)
            del rgb_in
        out = finish(
            *inputs, gains, ccm_arr, lift_val, lut=lut, white_level=wl,
            use_ccm=self.use_ccm, highlight_threshold=float(self.highlight_threshold),
            shade=self.shade, out=out_buf,
            green_clip_frac=self.green_clip_frac if fused_clip else None,
        )
        del inputs, out_buf
        if step:
            del work_dem
        if out is None:
            raise RuntimeError("mars_isp.finish_still_rgb unavailable")
        if timings is not None:
            mark(("demosaic+" if step else "") + ("neutralize+finish" if fused_clip else "finish"))

        if self.post_hook is not None:
            out = buffers.ascontiguousarray(self.post_hook(out))

        idx = 0
        steps = self.post_steps
        while idx < len(steps):
            step = steps[idx]
            if step == "chroma_nr" and idx + 1 < len(steps) and steps[idx + 1] == "defringe":
                inplace = out.itemsize == 1 and inplace_pair(self)
                post_buf = None if inplace else _get_post_buf(workspace, out)
                kw = dict(self.defringe_params) if self.defringe_params else {}
                fused = ops.denoise_chroma_defringe(
                    out,
                    chroma_strength=int(self.chroma_nr_strength),
                    gray_floor=self.chroma_gray_floor,
                    gray_y_lo=float(self.chroma_gray_y_lo),
                    gray_y_span=float(self.chroma_gray_y_span),
                    defringe_strength=float(self.defringe_strength),
                    out=post_buf, inplace=inplace,
                    **kw,
                )
                if fused is not None:
                    out = fused
                    if timings is not None:
                        mark("post.chroma_nr+defringe")
                    idx += 2
                    continue
            if step == "chroma_nr":
                out = _step_chroma_nr(out, self, workspace)
            elif step == "flip":
                out = _step_flip(out, self, workspace)
            else:
                out = POST_STEPS[step](out, self)
            if timings is not None:
                mark("post."+step)
            idx += 1

        return out
