"""Validated, camera-specific processing profiles. No image dependencies at import."""
from __future__ import annotations

import ctypes as ct
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
from time import perf_counter_ns

from ._ffi import _require_fn
from .isp.pipeline import IspPipeline, IspWorkspace, RAW_STEPS, POST_STEPS, DEMOSAIC_METHODS


@dataclass(frozen=True)
class _Rule:
    default: object
    low: float | None = None
    high: float | None = None
    choices: tuple = ()
    size: int = 0
    kind: type | None = None

    def parse(self, path, value):
        if value is None and self.default is None:
            return None
        if self.size:
            if not isinstance(value, (tuple, list)):
                raise ValueError(f"{path}: expected {self.size} numbers")
            if self.size == 9 and len(value) == 3 and all(isinstance(r, (list, tuple)) and len(r) == 3 for r in value):
                value = [v for row in value for v in row]
            if len(value) != self.size:
                raise ValueError(f"{path}: expected {self.size} numbers")
            item = _Rule(0.0, self.low, self.high)
            return tuple(item.parse(path, x) for x in value)
        if self.choices:
            if isinstance(self.default, tuple):
                if not isinstance(value, (tuple, list)) or not all(v in self.choices for v in value):
                    raise ValueError(f"{path}: expected steps from {self.choices}")
                return tuple(value)
            if value not in self.choices:
                raise ValueError(f"{path}: expected one of {self.choices}")
            return value
        kind = self.kind or type(self.default)
        if kind is float and type(value) in (float, int):
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{path}: number too large") from exc
            if not math.isfinite(value) or abs(value) > 3.4e38:
                raise ValueError(f"{path}: expected finite float32")
        elif type(value) is not kind:
            raise ValueError(f"{path}: expected {kind.__name__}")
        if ((self.low is not None and value < self.low)
                or (self.high is not None and value > self.high)):
            raise ValueError(f"{path}: expected {self.low}..{self.high}")
        return value


def _choice(default, *values):
    return _Rule(default, choices=values)


def _unit(value):
    return _Rule(value, 0, 1)


def _optional_int(low=0):
    return _Rule(None, low, 2147483647, kind=int)


_R = _Rule
_SCHEMA = {
    "runtime": dict(threads=_R(0, 0, 1024), simd=_choice("auto", "auto", "scalar"),
                    legacy_malvar=_R(False), tile_size=_R(0, 0, 1048576),
                    memory_limit_mb=_R(0, 0, min(1048576, ct.c_size_t(-1).value >> 20)),
                    block_size=_R(4096, 64, 1048576), reuse_buffers=_R(False), timings=_R(False),
                    fuse_color=_R(True), fuse_demosaic=_R(True), inplace_post=_R(True)),
    "isp": dict(
        pattern=_choice("RGGB", "RGGB", "GRBG", "GBRG", "BGGR"), white_level=_R(1023., 1, 65535),
        raw_steps=_choice(("dpc",), *RAW_STEPS), post_steps=_choice(("chroma_nr", "defringe"), *POST_STEPS),
        raw_only=_R(False), demosaic=_choice("malvar5x5", *DEMOSAIC_METHODS),
        hotpix_sigma=_R(6., 0), dpc_abs_thr=_R(12., 0), dpc_rel_thr=_R(.3, 0),
        denoise=dict(strength=_R(1., 0), radius=_R(2, 1, 8)), black_level_pct=_R(0., 0, 100),
        awb=dict(enabled=_R(True), gains=_R(None, 0, size=3), ring=_R((.32, .78), 0, size=2),
                 chroma_max=_R(.22, 1e-8), target_med=_R(.16, 1e-8, 1), floor=_unit(.02), ceil=_unit(.90),
                 gain_min=_R(.01, 1e-8), gain_max=_R(4., 0), luma_floor=_unit(.004),
                 target_samples=_R(80000, 1000, 2147483647)),
        ccm=_R((1., 0., 0., 0., 1., 0., 0., 0., 1.), size=9), use_ccm=_R(True),
        highlight_threshold=_unit(.70), do_neutralize_clipped=_R(False), green_clip_frac=_unit(.98),
        exposure_ev=_R(0., -149, 127), lift=_R(None, 0, kind=float), lift_max=_R(3.5, 1),
        lift_deadband=_R(1.05, 1), gamma=_R(1., 1e-6), shoulder=_R(0., 0),
        shade=_R(None, size=7), out16=_R(False),
        chroma_nr_strength=_R(4, 1, 255), chroma_gray_floor=_R(True),
        chroma_gray_y_lo=_R(12., 0), chroma_gray_y_span=_R(36., 0),
        defringe_strength=_R(.85, 0), defringe=dict(
            contrast_lo=_unit(.12), contrast_hi=_unit(.30), bright_lo=_unit(.35),
            bright_span=_unit(.20), sobel_gain=_R(4., 0), luma_shift=_unit(.704), max_frac=_unit(.12)),
        sharpen=dict(enabled=_R(False), radius=_R(1, 1, 64), threshold=_unit(0.),
                     amount=_R(.25, 0), spike_thresh=_R(6., 0)),
        ring_mask=_R(None, size=4), hflip=_R(False), vflip=_R(False)),
    "stitch": dict(
        axis=_choice("horizontal", "horizontal", "vertical"), min_overlap=_optional_int(8),
        max_drift=_R(8, 0, 2147483647), min_confidence=_unit(.55),
        fallback=_choice("zncc", "zncc", "sad"), curve=_choice("cosine", "cosine", "linear",
                                                              "twoband", "multiband", "hard", "overwrite"),
        blend_width=_optional_int(), low_band_width=_optional_int(),
        pyramid=dict(levels=_R(0, 0, 32), scale=_R(.5, .25, .9), coarse_size=_R(128, 16, 65536),
                     search_radius=_R(2, 1, 64)),
        phase=dict(enabled=_R(True), window=_R(False), threshold=_unit(.15),
                   band_divisor=_R(6, 2, 64), sample_grid=_R(384, 16, 4096),
                   guard_radius=_R(2, 0, 64), residual=_R(.22, 0, .5)),
        rotation=dict(enabled=_R(False), min_angle=_R(.08, 0, 45), max_angle=_R(5., 0, 45),
                      min_gap=_unit(.055), max_mad=_R(.4, 0, 45), tile=_R(96, 32, 512)),
        drift=dict(enabled=_R(True), link_threshold=_unit(.75)),
        closure=dict(min_overlap=_optional_int(8), max_overlap=_optional_int(8),
                     max_drift=_R(4, 0, 2147483647), min_confidence=_unit(.65))),
    "quality": dict(mode=_choice("off", "off", "report", "filter"),
                    min_focus=_R(20., 0), min_focus_ratio=_unit(.15),
                    min_mean=_R(15., 0, 255), max_mean=_R(240., 0, 255),
                    dark_level=_R(5, 0, 254), bright_level=_R(250, 1, 255),
                    max_clipped_pct=_R(10., 0, 100), max_dark_pct=_R(60., 0, 100),
                    duplicate_mae=_R(0., 0, 255), lookback=_R(1, 0, 2147483647)),
}


class _Section:
    __slots__ = ("_rules", "_path", "_values")

    def __init__(self, schema, path):
        object.__setattr__(self, "_rules", schema)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_values", {
            k: _Section(v, path+k+".") if isinstance(v, dict) else v.default
            for k, v in schema.items()})

    def __getattr__(self, key):
        if self._path == "isp." and key == "bayer_nr_strength":
            return self.denoise.strength
        if self._path == "runtime." and key == "auto_threads":
            return self.threads == 0
        if key not in self._values:
            raise AttributeError(self._path+key)
        return self._values[key]

    def __dir__(self):
        aliases = {"runtime.": {"auto_threads"}, "isp.": {"bayer_nr_strength"}}
        return sorted(set(super().__dir__()) | self._values.keys() | aliases.get(self._path, set()))

    def __setattr__(self, key, value):
        if self._path == "isp." and key == "bayer_nr_strength":
            self.denoise.strength = value
            return
        if self._path == "runtime." and key == "auto_threads":
            auto = _Rule(True).parse("runtime.auto_threads", value)
            self.threads = 0 if auto else (self.threads or 1)
            return
        rule = self._rules.get(key)
        if not isinstance(rule, _Rule):
            raise AttributeError(f"Unknown or non-leaf option: {self._path}{key}")
        self._values[key] = rule.parse(self._path+key, value)

    def update(self, data):
        if not isinstance(data, dict):
            raise ValueError(f"Expected settings object at {self._path}")
        if self._path == "isp." and "bayer_nr_strength" in data:
            data = dict(data)
            strength = data.pop("bayer_nr_strength")
            if "denoise" in data:
                raise ValueError("Use either denoise or legacy bayer_nr_strength")
            data["denoise"] = {"strength": strength}
        for key, value in data.items():
            if key not in self._rules:
                raise ValueError(f"Unknown setting: {self._path}{key}")
            if isinstance(self._rules[key], dict):
                self._values[key].update(value)
            else:
                setattr(self, key, value)

    def as_dict(self):
        return {k: v.as_dict() if isinstance(v, _Section) else v for k, v in self._values.items()}


class _Native(ct.Structure):
    _fields_ = [(key, ct.c_uint32) for key in (
        "threads", "disable_avx2", "block_size", "levels", "coarse_size", "radius",
        "phase_enabled", "window", "band_divisor", "grid", "guard", "rotation_tile",
        "dark_level", "bright_level")] + [(key, ct.c_double) for key in (
            "scale", "link_threshold", "residual", "max_angle", "rotation_gap", "max_mad")]


_PROFILES = {
    "balanced": {},
    "custom": {},
    "fast": {"isp": {"demosaic": "ea", "post_steps": [], "awb": {"target_samples": 20000}},
             "stitch": {"drift": {"enabled": False}, "pyramid": {"coarse_size": 64}}},
    "quality": {"isp": {"demosaic": "rcd", "awb": {"target_samples": 160000}},
                "stitch": {"curve": "twoband", "rotation": {"enabled": True},
                           "pyramid": {"search_radius": 4}}, "quality": {"mode": "report"}},
}


def _rules(schema, prefix=""):
    for name, rule in schema.items():
        key = prefix + name
        if isinstance(rule, dict):
            yield from _rules(rule, key+".")
        else:
            yield key, rule


def _modules():
    import mars_isp as mars
    return {"": mars, "stitch": mars.stitch, "cv": mars.cv, "ops": mars.ops,
            "isp": mars.isp, "io": mars.io}


def _operation(name):
    if not isinstance(name, str):
        raise ValueError("Expected operation name")
    module, _, key = name.rpartition(".")
    api = _modules().get(module)
    if api is None or key not in api.__all__ or not inspect.isfunction(getattr(api, key, None)):
        raise ValueError(f"Unknown public operation: {name}")
    return getattr(api, key)


class Config(_Section):
    """Reusable per-camera settings. Changes apply on the next configured call."""

    __slots__ = ("profile", "timings", "_operations", "_cameras", "_workspace")
    profiles = tuple(_PROFILES)

    def __init__(self, profile="balanced"):
        if not isinstance(profile, str) or profile not in _PROFILES:
            raise ValueError(f"Expected profile in {self.profiles}")
        super().__init__(_SCHEMA, "")
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "timings", {})
        object.__setattr__(self, "_operations", {})
        object.__setattr__(self, "_cameras", {})
        object.__setattr__(self, "_workspace", IspWorkspace())
        self.update(_PROFILES[profile])

    @staticmethod
    def ranges():
        return {key: dict(default=r.default, minimum=r.low, maximum=r.high,
                          choices=r.choices, size=r.size, nullable=r.default is None)
                for key, r in _rules(_SCHEMA)}

    @staticmethod
    def operations():
        """All public function names and signatures available through call()."""
        return {(key + "." if key else "") + name: str(inspect.signature(getattr(module, name)))
                for key, module in _modules().items()
                for name in module.__all__ if inspect.isfunction(getattr(module, name, None))}

    def set_bit_depth(self, bits):
        """Set the full-scale Bayer white level. Does not unpack source bytes."""
        if type(bits) is not int or not 1 <= bits <= 16:
            raise ValueError("Expected 1..16 significant bits")
        self.isp.white_level = (1 << bits) - 1
        return self

    def enable_step(self, name, enabled=True):
        """Toggle an ordered stage, appending newly enabled stages."""
        if type(enabled) is not bool or name not in (*RAW_STEPS, *POST_STEPS):
            raise ValueError("Expected a raw or post stage and a boolean")
        key = "raw_steps" if name in RAW_STEPS else "post_steps"
        steps = getattr(self.isp, key)
        if enabled and name not in steps and name != "sharpen_y":
            setattr(self.isp, key, steps + (name,))
        elif not enabled:
            setattr(self.isp, key, tuple(k for k in steps if k != name))
        if name == "sharpen_y":
            self.isp.sharpen.enabled = enabled
        if not enabled:
            if name == "black_level":
                self.isp.black_level_pct = 0
            elif name == "mask_ring":
                self.isp.ring_mask = None
            elif name == "flip":
                self.isp.hflip = self.isp.vflip = False
        return self

    def reset(self, profile="balanced"):
        cameras = self._cameras
        self.__init__(profile)
        object.__setattr__(self, "_cameras", cameras)
        return self

    def validate(self):
        q, s, a = self.quality, self.stitch, self.isp.awb
        if q.dark_level >= q.bright_level or q.min_mean > q.max_mean:
            raise ValueError("Inconsistent quality thresholds")
        if ct.c_float(a.floor).value >= ct.c_float(a.ceil).value or a.gain_min > a.gain_max or a.ring[0] > a.ring[1]:
            raise ValueError("Inconsistent AWB bounds")
        if self.isp.defringe.contrast_lo > self.isp.defringe.contrast_hi:
            raise ValueError("Inconsistent defringe contrast thresholds")
        if s.rotation.min_angle > s.rotation.max_angle:
            raise ValueError("Inconsistent rotation bounds")
        c = s.closure
        if c.min_overlap is not None and c.max_overlap is not None and c.min_overlap > c.max_overlap:
            raise ValueError("Inconsistent closure overlap bounds")
        return self

    def configure(self, operation, **options):
        """Store JSON-compatible keyword settings for cfg.call(operation, ...)."""
        fn = _operation(operation)
        signature = inspect.signature(fn)
        signature.bind_partial(**options)
        for key, value in options.items():
            param = signature.parameters.get(key)
            if not param or key in ("out", "workspace", "callback", "timings", "linear_hook", "post_hook") or param.kind in (
                    param.VAR_KEYWORD, param.VAR_POSITIONAL, param.POSITIONAL_ONLY):
                raise ValueError(f"Unsupported option {operation}.{key}")
            if param.default is not None and param.default is not inspect.Parameter.empty:
                kind = type(param.default)
                if kind in (float, int, str, bool) and type(value) is not kind:
                    if not (kind is float and type(value) is int):
                        raise ValueError(f"Invalid type for {operation}.{key}")
        checked = json.loads(json.dumps(options, allow_nan=False))
        self._operations.setdefault(operation, {}).update(checked)
        return self

    def to_dict(self):
        self.validate()
        return dict(version=1, profile=self.profile, settings=self.as_dict(),
                    operations=deepcopy(self._operations), cameras=deepcopy(self._cameras))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1 or set(data) - {
                "version", "profile", "settings", "operations", "cameras"}:
            raise ValueError("Expected a version 1 mars-isp configuration")
        for key in ("operations", "cameras"):
            group = data.get(key, {})
            if not isinstance(group, dict) or any(not isinstance(v, dict) for v in group.values()):
                raise ValueError(f"Expected a mapping of objects for {key}")
        cfg = cls(data.get("profile", "balanced"))
        cfg.update(data.get("settings", {}))
        for name, opts in data.get("operations", {}).items():
            cfg.configure(name, **opts)
        for name, camera in data.get("cameras", {}).items():
            if not isinstance(camera, dict) or camera.get("cameras"):
                raise ValueError("Invalid nested camera profile")
            cfg.remember_camera(name, cls.from_dict(camera))
        return cfg.validate()

    def remember_camera(self, name, config=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a camera name")
        data = (config or self).to_dict()
        del data["cameras"]
        self._cameras[name] = data

    def for_camera(self, name):
        return self.from_dict(self._cameras[name])

    def save(self, path):
        text = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)
        Path(path).write_text(text+"\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @contextmanager
    def active(self):
        """Synchronous native scope. Restores the previous state even on error."""
        self.validate()
        r, s, q = self.runtime, self.stitch, self.quality
        p, f, t = s.pyramid, s.phase, s.rotation
        native = _Native(r.threads, r.simd == "scalar", r.block_size, p.levels, p.coarse_size,
                         p.search_radius, f.enabled, f.window, f.band_divisor, f.sample_grid,
                         f.guard_radius, t.tile, q.dark_level, q.bright_level, p.scale,
                         s.drift.link_threshold, f.residual, t.max_angle, t.min_gap, t.max_mad)
        swap = _require_fn("mars_isp_swap_options_v1", (ct.c_void_p,))
        malvar = _require_fn("mars_isp_swap_legacy_malvar_v1", (ct.c_int,), strict=False)
        previous = None
        if swap(ct.byref(native)):
            raise ValueError("Native library rejected processing options")
        try:
            if malvar is not None:
                previous = malvar(int(r.legacy_malvar))
            yield self
        finally:
            if previous is not None:
                malvar(previous)
            swap(ct.byref(native))

    def _invoke(self, fn, /, *args, **kwargs):
        self.timings.clear()
        with self.active():
            if not self.runtime.timings:
                return fn(*args, **kwargs)
            start = perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                self.timings["total_ms"] = (perf_counter_ns()-start)/1e6

    def call(self, operation, *args, **kwargs):
        fn = _operation(operation)
        opts = self._operations.get(operation, {})
        if opts:
            bound = inspect.signature(fn).bind_partial(*args, **kwargs)
            kwargs = {**{k: v for k, v in opts.items() if k not in bound.arguments}, **kwargs}
        if operation in ("sharpen_y", "ops.sharpen_y", "denoise_bayer", "ops.denoise_bayer"):
            kwargs.setdefault("tile_size", self.runtime.tile_size)
            kwargs.setdefault("memory_limit_mb", self.runtime.memory_limit_mb)
        return self._invoke(fn, *args, **kwargs)

    def pipeline(self, **overrides):
        """Construct an IspPipeline snapshot. Supply maps and hooks separately."""
        self.validate()
        kw = self.isp.as_dict()
        for key in ("white_level", "pattern"):
            kw.pop(key)
        a = kw.pop("awb")
        kw["awb"] = (a["gains"] or "auto") if a["enabled"] else None
        for key in ("ring", "chroma_max", "target_med"):
            kw[key] = a[key]
        for key in ("gain_min", "gain_max", "ceil", "floor", "luma_floor", "target_samples"):
            kw["wb_"+key] = a[key]
        kw["defringe_params"] = kw.pop("defringe")
        denoise = kw.pop("denoise")
        kw["bayer_nr_radius"] = denoise["radius"]
        kw["bayer_nr_strength"] = denoise["strength"]
        kw["fuse_color"] = self.runtime.fuse_color
        kw["fuse_demosaic"] = self.runtime.fuse_demosaic
        kw["inplace_post"] = self.runtime.inplace_post
        kw["tile_size"] = self.runtime.tile_size
        kw["memory_limit_mb"] = self.runtime.memory_limit_mb
        sharp = kw.pop("sharpen")
        kw["sharpen_radius"] = sharp["radius"]
        kw["sharpen_threshold"] = sharp["threshold"]
        kw["sharpen_amount"] = sharp["amount"]
        kw["sharpen_spike_thresh"] = sharp["spike_thresh"]
        for step, enabled in (("sharpen_y", sharp["enabled"]), ("mask_ring", kw["ring_mask"] is not None),
                              ("flip", kw["hflip"] or kw["vflip"])):
            if enabled and step not in kw["post_steps"]:
                kw["post_steps"] += (step,)
        return IspPipeline(**{**kw, **overrides})

    @property
    def workspace(self):
        """Internal workspace used when runtime.reuse_buffers is enabled."""
        return self._workspace

    def memory_plan(self, raw, *, white_level=None, workspace=None, **overrides):
        """Return the buffer plan for the next run without touching the input."""
        if workspace is None and self.runtime.reuse_buffers:
            workspace = self._workspace
        with self.active():
            return self.pipeline(**overrides).memory_plan(
                raw, self.isp.white_level if white_level is None else white_level, workspace=workspace)

    def run(self, raw, *, pattern=None, white_level=None, workspace=None, **overrides):
        if workspace is None and self.runtime.reuse_buffers:
            workspace = self._workspace
        return self._invoke(self.pipeline(**overrides).run, raw,
                            self.isp.pattern if pattern is None else pattern,
                            self.isp.white_level if white_level is None else white_level,
                            workspace=workspace, timings=self.timings if self.runtime.timings else None)

    def _quality(self):
        return {k: v for k, v in self.quality.as_dict().items()
                if k not in ("mode", "dark_level", "bright_level")}

    def frame_quality(self, frames, **kwargs):
        return self.call("stitch.frame_quality", frames, **{**self._quality(), **kwargs})

    def phase_correlate(self, reference, moving, **kwargs):
        kwargs.setdefault("window", self.stitch.phase.window)
        return self.call("phase_correlate", reference, moving, **kwargs)

    def _alignment(self):
        s = self.stitch
        return dict(axis=s.axis, min_overlap=s.min_overlap, max_drift=s.max_drift,
                    phase_threshold=s.phase.threshold, min_confidence=s.min_confidence,
                    fallback=s.fallback, correct_drift=s.drift.enabled)

    def align(self, frames, **kwargs):
        return self.call("stitch.align_pyramid", frames, **{**self._alignment(), **kwargs})

    def stitch_stream(self, frames, out_path, **kwargs):
        s = self.stitch
        opts = dict(axis=s.axis, curve=s.curve, blend_width=s.blend_width,
                    low_band_width=s.low_band_width)
        opts.update(self._operations.get("stitch.stitch_stream", {}))
        return self.call("stitch.stitch_stream", frames, out_path, **{**opts, **kwargs})

    def stitch_frames(self, frames, **kwargs):
        s = self.stitch
        opts = dict(self._alignment(), curve=s.curve, blend_width=s.blend_width,
                    low_band_width=s.low_band_width, correct_rotation=s.rotation.enabled,
                    min_rotation=s.rotation.min_angle, quality=self.quality.mode)
        opts.update(kwargs)
        if opts["quality"] != "off":
            opts["quality_options"] = {**self._quality(), **(opts.get("quality_options") or {})}
        opts.setdefault("timings", self.timings if self.runtime.timings else None)
        return self.call("stitch.stitch_pyramid_with_report", frames, **opts)

    def close_panorama(self, strip, **kwargs):
        opts = dict(self.stitch.closure.as_dict(), axis=self.stitch.axis)
        opts.update(kwargs)
        if opts["min_overlap"] is None or opts["max_overlap"] is None:
            raise ValueError("Specify min_overlap and max_overlap for closure")
        return self.call("stitch.close_panorama", strip, **opts)
