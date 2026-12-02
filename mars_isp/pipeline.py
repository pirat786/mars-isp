"""Declarative, modular ISP pipeline for standalone mars_isp users."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import mars_isp

_IDENTITY_CCM = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@dataclass
class IspPipeline:
    """Configurable Bayer -> RGB ISP pipeline with reorderable stages.

    Any step in ``raw_steps`` or ``post_steps`` can be enabled, disabled, or reordered.
    Custom ``linear_hook`` / ``post_hook`` callables can be injected between stages.
    """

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
    out16: bool = False

    # Post-sRGB steps
    post_steps: tuple[str, ...] = ("chroma_nr", "defringe")
    chroma_nr_strength: int = 4
    chroma_gray_floor: bool = True
    defringe_strength: float = 0.85
    sharpen_amount: float = 0.25
    sharpen_spike_thresh: float = 6.0
    ring_mask: tuple[float, float, float, float] | None = None
    hflip: bool = False
    vflip: bool = False

    # Optional user hooks
    linear_hook: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)
    post_hook: Callable[[Any], Any] | None = field(default=None, repr=False, compare=False)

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
        for key in ("raw_steps", "post_steps"):
            if key in kw and isinstance(kw[key], list):
                kw[key] = tuple(kw[key])
        for key in ("ring", "shade", "ring_mask"):
            if key in kw and isinstance(kw[key], list):
                kw[key] = tuple(kw[key])
        return cls(**{k: v for k, v in kw.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        parts = list(self.raw_steps)
        if self.black_level_pct > 0:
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
        tone.append("srgb")
        parts.append("+".join(tone))
        parts.extend(self.post_steps)
        return " -> ".join(parts)

    def run(self, raw, pattern: str = "RGGB", white_level: float = 1023.0):
        """Execute the configured pipeline on a 2D uint8/uint16 Bayer array."""
        import numpy as np

        work = np.ascontiguousarray(raw)
        wl = float(white_level)

        for step in self.raw_steps:
            if step == "hotpix":
                res = mars_isp.hotpix_cfa(work, sigma=float(self.hotpix_sigma))
                if res is not None:
                    work = res
            elif step == "dpc":
                res = mars_isp.correct_defect_pixels(
                    work, wl, self.defect_map,
                    abs_thr_10bit=float(self.dpc_abs_thr), rel_thr=float(self.dpc_rel_thr),
                )
                if res is not None:
                    work = res[0]
            elif step == "bayer_nr":
                res = mars_isp.denoise_bayer(work, strength=float(self.bayer_nr_strength), white_level=wl)
                if res is not None:
                    work = res
            elif step == "lsc_mesh" and self.lsc_mesh_data is not None:
                res = mars_isp.lsc_mesh(work, self.lsc_mesh_data)
                if res is not None:
                    work = res

        if self.black_level_pct > 0.0:
            pedestal = wl * (float(self.black_level_pct) / 100.0)
            work = np.clip(work.astype(np.float32) - pedestal, 0.0, wl) * (wl / max(wl - pedestal, 1.0))

        # demosaic expects uint8 or uint16
        if work.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
            max_v = 255.0 if wl <= 255.5 else 65535.0
            work_dem = np.clip(np.rint(work), 0, int(max_v)).astype(np.uint8 if wl <= 255.5 else np.uint16)
        else:
            work_dem = work

        rgb = mars_isp.demosaic(work_dem, pattern, method=self.demosaic)
        if rgb is None:
            raise RuntimeError(f"mars_isp.demosaic unavailable for method={self.demosaic!r}")

        if self.raw_only:
            out_max = 65535.0 if self.out16 else 255.0
            out_dtype = np.uint16 if self.out16 else np.uint8
            scale = out_max / max(wl, 1.0)
            return np.clip(np.rint(rgb.astype(np.float32) * scale), 0, int(out_max)).astype(out_dtype)

        rgb_f = np.ascontiguousarray(rgb, dtype=np.float32)
        if self.linear_hook is not None:
            rgb_f = np.ascontiguousarray(self.linear_hook(rgb_f), dtype=np.float32)

        ccm_arr = np.asarray(self.ccm, dtype=np.float32).reshape(3, 3)
        if isinstance(self.awb, (tuple, list)):
            gains_in = tuple(float(v) for v in self.awb[:3])
        elif self.awb in (None, "off", "none"):
            gains_in = (1.0, 1.0, 1.0)
        else:
            gains_in = None

        wb_lift = mars_isp.auto_wb_lift(
            rgb_f, ccm_arr, wl,
            use_ccm=self.use_ccm, gains=gains_in,
            ring=self.ring, chroma_max=self.chroma_max, target_med=self.target_med,
        )
        if wb_lift is not None:
            gains, auto_lift = wb_lift
        else:
            gains, auto_lift = (gains_in or (1.0, 1.0, 1.0)), 1.0

        if self.do_neutralize_clipped:
            mars_isp.neutralize_clipped(rgb_f, wl, gains)

        lift_val = float(self.lift) if self.lift is not None else float(auto_lift)
        lut = mars_isp.srgb_lut(wl, gamma=float(self.gamma), shoulder=float(self.shoulder), out16=self.out16)
        out = mars_isp.finish_still_rgb(
            rgb_f, gains, ccm_arr, lift_val, lut=lut, white_level=wl,
            use_ccm=self.use_ccm, highlight_threshold=float(self.highlight_threshold),
            shade=self.shade,
        )
        if out is None:
            raise RuntimeError("mars_isp.finish_still_rgb unavailable")

        if self.post_hook is not None:
            out = np.ascontiguousarray(self.post_hook(out))

        for step in self.post_steps:
            if step == "chroma_nr":
                res = mars_isp.denoise_chroma(out, strength=int(self.chroma_nr_strength), gray_floor=self.chroma_gray_floor)
                if res is not None:
                    out = res
            elif step == "defringe":
                res = mars_isp.defringe(out, strength=float(self.defringe_strength))
                if res is not None:
                    out = res
            elif step == "sharpen_y":
                res = mars_isp.sharpen_y(out, amount=float(self.sharpen_amount), spike_thresh=float(self.sharpen_spike_thresh))
                if res is not None:
                    out = res
            elif step == "mask_ring" and self.ring_mask is not None:
                res = mars_isp.mask_ring(out, *self.ring_mask)
                if res is not None:
                    out = res
            elif step == "flip" and (self.hflip or self.vflip):
                res = mars_isp.flip_rgb(out, hflip=self.hflip, vflip=self.vflip)
                if res is not None:
                    out = res

        return out
