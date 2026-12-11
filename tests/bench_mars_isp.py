"""Performance benchmark for mars_isp (20 MP 5472x3648): old vs new approaches."""
from __future__ import annotations

import time
import numpy as np
import mars_isp


def bench(name: str, fn, runs: int = 3, warmup: int = 1) -> float | None:
    for _ in range(warmup):
        res = fn()
        if res is None or res is False:
            print(f"{name:<44} | N/A")
            return None
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    med = sorted(times)[len(times) // 2]
    print(f"{name:<44} | {med:8.2f} ms (min {min(times):.2f}, max {max(times):.2f})")
    return med


def main() -> None:
    w, h = 5472, 3648
    rng = np.random.default_rng(42)
    bayer16 = rng.integers(40, 980, (h, w), dtype=np.uint16)
    rgb8 = rng.integers(10, 240, (h, w, 3), dtype=np.uint8)
    rgb16 = rng.integers(40, 980, (h, w, 3), dtype=np.uint16)
    rgbf = rgb16.astype(np.float32)
    ccm = np.eye(3, dtype=np.float32)
    gains = (1.6, 1.0, 1.9)
    lut8 = mars_isp.srgb_lut(1023.0, out16=False)
    mx = np.full((h, w), 100.5, dtype=np.float32)
    my = np.full((h, w), 100.5, dtype=np.float32)

    print(f"Frame: {w}x{h} ({w*h/1e6:.2f} MP), mars_isp ABI v{mars_isp.abi_version()}")
    print("-" * 78)

    bench("black_level (u16, native)", lambda: mars_isp.black_level(bayer16, 5.0, 1023.0))
    bench("auto_wb_lift (old f32)", lambda: mars_isp.auto_wb_lift(rgbf, ccm, 1023.0))
    bench("auto_wb_lift (new u16 zero-alloc)", lambda: mars_isp.auto_wb_lift(rgb16, ccm, 1023.0))
    bench("finish_still_rgb (old f32->u8)", lambda: mars_isp.finish_still_rgb(rgbf, gains, ccm, 1.2, lut8, 1023.0))
    bench("finish_still_rgb (new u16->u8)", lambda: mars_isp.finish_still_rgb(rgb16, gains, ccm, 1.2, lut8, 1023.0))

    ws = mars_isp.IspWorkspace()
    pipe = mars_isp.IspPipeline()
    bench("IspPipeline.run (new u16 + workspace)", lambda: pipe.run(bayer16, workspace=ws))
    bench("frame_stats (new u16)", lambda: mars_isp.frame_stats(bayer16, 1023.0))
    bench("remap (u8, fast Q8)", lambda: mars_isp.remap(rgb8, mx, my))
    bench("polar_unwrap (4096x1400 u8, fast Q8)", lambda: mars_isp.polar_unwrap(rgb8, w / 2, h / 2, 400.0, 1800.0, 4096, 1400))
    bench("resize (20MP -> 1080p u8)", lambda: mars_isp.resize(rgb8, 1920, 1080))
    rgb4k = np.ascontiguousarray(rgb8[:2160, :3840])
    bench("encode_png (4K u8, level=1)", lambda: mars_isp.encode_png(rgb4k, level=1))
    bench("encode_png (4K u8, level=9)", lambda: mars_isp.encode_png(rgb4k, level=9))
    bench("encode_jpeg (4K u8, q=85)", lambda: mars_isp.encode_jpeg(rgb4k, quality=85))
    bench("compress_strip_bgr (4K u8, level=1)", lambda: mars_isp.compress_strip_bgr(rgb4k, 1, 1))

    # Realistic 20 MP scene (smooth gradient + sharp edges + 0.1% hot pixels)
    yy, xx = np.mgrid[0:h, 0:w]
    real_raw = ((xx // 16 + yy // 16) * 7 % 800 + 80).astype(np.uint16)
    hot_idx = rng.integers(0, h * w, size=(h * w) // 1000)
    real_raw.reshape(-1)[hot_idx] = 1020
    real_rgb = np.stack([
        ((xx * 255) // w).astype(np.uint8),
        ((yy * 255) // h).astype(np.uint8),
        (((xx ^ yy) >> 3) & 255).astype(np.uint8),
    ], axis=-1).copy()
    real_4k = np.ascontiguousarray(real_rgb[:2160, :3840])
    print("-" * 78)
    bench("dpc (20MP u16, realistic 0.1% hot)", lambda: mars_isp.correct_defect_pixels(real_raw, 1023.0, keep_u16=True))
    bench("defringe (20MP u8, realistic)", lambda: mars_isp.defringe(real_rgb.copy()))
    bench("IspPipeline.run (20MP realistic+ws)", lambda: pipe.run(real_raw, workspace=ws))
    p1_b = mars_isp.encode_png(real_4k, level=1)
    p9_b = mars_isp.encode_png(real_4k, level=9)
    bench(f"encode_png (4K real, lvl=1, {len(p1_b)/1e6:.2f}MB)", lambda: mars_isp.encode_png(real_4k, level=1))
    bench(f"encode_png (4K real, lvl=9, {len(p9_b)/1e6:.2f}MB)", lambda: mars_isp.encode_png(real_4k, level=9))


if __name__ == "__main__":
    main()
