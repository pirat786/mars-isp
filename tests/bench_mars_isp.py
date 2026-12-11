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
    print("  -- IspPipeline.run breakdown (20MP realistic+ws) --")
    real_dpc = ws.get_raw(real_raw.shape, real_raw.dtype)
    real_dem = ws.get_demosaic((*real_raw.shape, 3), real_raw.dtype)
    real_out = ws.get_out((*real_raw.shape, 3), np.dtype("uint8"))
    real_post = ws.get_post((*real_raw.shape, 3), np.dtype("uint8"))
    bench("  1) dpc (u16 -> u16)", lambda: mars_isp.correct_defect_pixels(real_raw, 1023.0, keep_u16=True, out=real_dpc))
    bench("  2) demosaic (malvar5x5 u16)", lambda: mars_isp.demosaic(real_dpc, "RGGB", out=real_dem, method="malvar5x5"))
    bench("  3) auto_wb_lift (u16)", lambda: mars_isp.auto_wb_lift(real_dem, ccm, 1023.0))
    bench("  4) finish_still_rgb (u16 -> u8)", lambda: mars_isp.finish_still_rgb(real_dem, gains, ccm, 1.2, lut8, 1023.0, out=real_out))
    bench("  5) denoise_chroma (u8)", lambda: mars_isp.denoise_chroma(real_out, out=real_post))
    bench("  6) defringe (u8)", lambda: mars_isp.defringe(real_post.copy()))
    p1_b = mars_isp.encode_png(real_4k, level=1)
    p9_b = mars_isp.encode_png(real_4k, level=9)
    bench(f"encode_png (4K real, lvl=1, {len(p1_b)/1e6:.2f}MB)", lambda: mars_isp.encode_png(real_4k, level=1))
    bench(f"encode_png (4K real, lvl=9, {len(p9_b)/1e6:.2f}MB)", lambda: mars_isp.encode_png(real_4k, level=9))

    # Classical CV operations (20 MP / 1080p)
    print("-" * 78)
    print("CV ops (mars_isp vs cv2 / PIL / NumPy):")
    gray8 = np.ascontiguousarray(rgb8[:, :, 0])
    gray8_1080 = np.ascontiguousarray(gray8[:1080, :1920])
    tmpl = np.ascontiguousarray(gray8[100:228, 100:228])
    kern3 = np.array([[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    mask8 = (gray8 > 128).astype(np.uint8) * 255
    dst_rgb = np.empty_like(rgb8)
    dst_gray = np.empty_like(gray8)
    bench("clahe (20MP gray u8, 8x8)", lambda: mars_isp.clahe(gray8, 2.0, (8, 8)))
    bench("median_blur (20MP gray u8, k=3)", lambda: mars_isp.median_blur(gray8, 3))
    bench("threshold (20MP gray u8, otsu)", lambda: mars_isp.threshold(gray8, 0, 255, "otsu"))
    bench("in_range (20MP rgb u8)", lambda: mars_isp.in_range(rgb8, (20, 20, 20), (200, 200, 200)))
    bench("in_range (20MP rgb u8, NumPy)", lambda: ((rgb8 >= np.array([20, 20, 20], dtype=np.uint8)) & (rgb8 <= np.array([200, 200, 200], dtype=np.uint8))).all(axis=2))
    bench("copy_masked (20MP rgb u8)", lambda: mars_isp.copy_masked(rgb8, mask8, dst_rgb))
    bench("laplacian (20MP gray u8)", lambda: mars_isp.laplacian(gray8))
    bench("filter2d (20MP gray u8, 3x3)", lambda: mars_isp.filter2d(gray8, kern3))
    bench("integral (20MP gray u8)", lambda: mars_isp.integral(gray8))
    bench("integral (20MP gray u8, NumPy)", lambda: np.cumsum(np.cumsum(gray8, axis=0, dtype=np.uint64), axis=1, dtype=np.uint64))
    bench("match_template (1080p vs 128x128)", lambda: mars_isp.match_template(gray8_1080, tmpl))
    bench("gaussian_blur (20MP gray u8, s=1.5)", lambda: mars_isp.gaussian_blur(gray8, 1.5, out=dst_gray))
    bench("erode (20MP gray u8, k=3)", lambda: mars_isp.erode(gray8, 3, out=dst_gray))
    bench("dilate (20MP gray u8, k=3)", lambda: mars_isp.dilate(gray8, 3, out=dst_gray))

    try:
        import cv2
        clahe_cv = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        bench("clahe (20MP gray u8, cv2)", lambda: clahe_cv.apply(gray8))
        bench("median_blur (20MP gray u8, cv2)", lambda: cv2.medianBlur(gray8, 3))
        bench("threshold otsu (20MP gray u8, cv2)", lambda: cv2.threshold(gray8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU))
        bench("in_range (20MP rgb u8, cv2)", lambda: cv2.inRange(rgb8, (20, 20, 20), (200, 200, 200)))
        bench("copy_masked (20MP rgb u8, cv2)", lambda: cv2.copyTo(rgb8, mask8, dst_rgb))
        bench("laplacian (20MP gray u8, cv2)", lambda: cv2.Laplacian(gray8, cv2.CV_16S))
        bench("filter2d (20MP gray u8, cv2)", lambda: cv2.filter2D(gray8, -1, kern3))
        bench("integral (20MP gray u8, cv2)", lambda: cv2.integral(gray8))
        bench("match_template (1080p, cv2)", lambda: cv2.matchTemplate(gray8_1080, tmpl, cv2.TM_CCOEFF_NORMED))
    except ImportError:
        print("  (cv2 not installed; skipping OpenCV comparison)")

    # Pillow & NumPy replacements (20 MP / 4K)
    print("-" * 78)
    print("Pillow & NumPy replacements (mars_isp vs PIL/NumPy):")
    jpg4k = mars_isp.encode_jpeg(real_4k, quality=85)
    bench("decode_jpeg (4K, mars_isp)", lambda: mars_isp.decode_jpeg(jpg4k))
    bench("decode_png (4K, mars_isp)", lambda: mars_isp.decode_png(p1_b))
    try:
        from PIL import Image, ImageFilter, ImageOps
        import io
        pil_img = Image.fromarray(real_rgb)
        pil_gray = Image.fromarray(gray8)
        bench("decode_jpeg (4K, Pillow)", lambda: np.asarray(Image.open(io.BytesIO(jpg4k))))
        bench("decode_png (4K, Pillow)", lambda: np.asarray(Image.open(io.BytesIO(p1_b))))
        bench("resize 20MP->1080p (Pillow)", lambda: np.asarray(pil_img.resize((1920, 1080), Image.Resampling.BILINEAR)))
        bench("median_blur k=3 (20MP gray, Pillow)", lambda: np.asarray(pil_gray.filter(ImageFilter.MedianFilter(3))))
        bench("gaussian_blur s=1.5 (20MP, Pillow)", lambda: np.asarray(pil_gray.filter(ImageFilter.GaussianBlur(1.5))))
        bench("autocontrast (20MP, mars_isp)", lambda: mars_isp.autocontrast(real_rgb, out=dst_rgb))
        bench("autocontrast (20MP, Pillow)", lambda: ImageOps.autocontrast(pil_img))
        bench("equalize (20MP, mars_isp)", lambda: mars_isp.equalize(real_rgb, out=dst_rgb))
        bench("equalize (20MP, Pillow)", lambda: ImageOps.equalize(pil_img))
    except ImportError:
        pass

    bench("rot90 90deg (20MP, mars_isp)", lambda: mars_isp.rot90(rgb8, 1))
    bench("rot90 90deg (20MP, NumPy)", lambda: np.ascontiguousarray(np.rot90(rgb8, 1)))
    bench("convert rgb->bgr (20MP, mars_isp)", lambda: mars_isp.convert(rgb8, "rgb_to_bgr", out=dst_rgb))
    bench("convert rgb->bgr (20MP, NumPy)", lambda: np.ascontiguousarray(rgb8[:, :, ::-1]))
    bench("absdiff (20MP, mars_isp)", lambda: mars_isp.absdiff(rgb8, real_rgb, out=dst_rgb))
    bench("absdiff (20MP, NumPy)", lambda: np.abs(rgb8.astype(np.int16) - real_rgb.astype(np.int16)).astype(np.uint8))
    bench("histogram (20MP rgb, mars_isp)", lambda: mars_isp.histogram(rgb8))
    bench("histogram (20MP rgb, NumPy)", lambda: [np.bincount(rgb8[:, :, c].ravel(), minlength=256) for c in range(3)])


if __name__ == "__main__":
    main()
