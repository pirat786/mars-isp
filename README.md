# mars-isp (Mars Native ISP & Aravis Capture)

[English](#english) | [Русский](#русский)

---

## English

### Image without NumPy or Pillow

Build the native library and install the wheel from this checkout. The previously published 0.10.2 wheels predate this change. NumPy is optional for the example below. Install `.[numpy]` for the existing ndarray API.

```python
import mars_isp as mars

image = mars.imread("photo.png")
small = image.resize(960, 540).normalize().gamma(0.45)
print(small.shape, small.mean())
small.save("result.png")
```

`Image.from_buffer(data, width, height, channels=1, dtype="uint8")` borrows a writable, aligned, tightly packed buffer in native byte order. Keep camera leases valid until processing ends. Pass `copy=True` for an independent copy of packed input. Use `image.buffer` for a typed memoryview and `np.asarray(image)` for a shared ndarray. An `IspWorkspace` can overwrite previous outputs on the next call. Use `image.copy()` to retain them.

High-performance native RAW/RGB image processing (ISP) and Linux USB3 Vision / GenICam capture library written in **Rust** with **x86_64 AVX2**, **ARM64 NEON**, and multi-threaded processing, exposed to **Python (NumPy)** via zero-copy `ctypes` ABI.

### Image files and camera payloads

`imread(path)` and `imdecode(data)` recognize PNG, JPEG, TIFF, BigTIFF, still WebP, binary PGM/PPM and uncompressed BMP by signature. `image_info(source)` reports the layout of a selected page. `imwrite(path, image)` chooses the encoder by suffix or explicit `format=`. Use `imencode(image, format)` for bytes. TIFF and WebP are independent default Cargo features. See [format support](#p6-formats) for pixel layouts, limits, and examples.

### Packed RAW and software exposure control

`mars.unpack_raw(data, width, height, packing, stride=None, as_image=True)` produces an unscaled native uint16 plane. Use `mipi10`, `mipi12`, `mipi14` for complete groups of 4, 2, 4 pixels or `raw12le`, `raw14le` for byte-aligned rows of consecutive LSB-first samples. Pass the stride in bytes including padding. The final row needs only its payload. The camera must supply the matching packing.

`mars.recommend_exposure(raw, current_us, white_level=4095)` returns a suggestion only. Set the white level for your sensor. The defaults are 255 for uint8 and 1023 for uint16. Pass the actual exposure of each frame. See the [packing table and example](#raw-packing).

### Sensor profiles and registered exposures

`temperature_profile` interpolates dark or flat reference planes in sensor units. Use `fit_ccm` with paired **linear** RGB chart samples and assign the nine coefficients to `cfg.isp.ccm`. `correct_chromatic` samples red and blue relative to green. For matching, registered inputs use `temporal_raw` at a fixed exposure or `merge_hdr` and `exposure_fusion` for a bracket. `local_tone_map` compresses linear HDR RGB into [0,1] before display encoding. See the [examples and parameter ranges](#sensor-p5).

### Camera profiles and processing settings

Use a matching native build with `mars_isp_swap_options_v1`. Changes take effect on the next configured call. The example assumes a Bayer frame `raw` and overlapping frames `frames`. See [parameter tables and function index](CONFIG_AUDIT.md).

```python
import mars_isp as mars

cfg = mars.Config("balanced")
cfg.set_bit_depth(10)
cfg.isp.exposure_ev = 1.5
cfg.isp.awb.enabled = True
cfg.isp.sharpen.enabled = True
cfg.isp.sharpen.amount = 0.8
cfg.isp.sharpen.radius = 3
cfg.isp.sharpen.threshold = 0.02
cfg.enable_step("bayer_nr")
cfg.isp.denoise.radius = 5
cfg.isp.denoise.strength = 0.8
cfg.runtime.tile_size = 256
cfg.runtime.memory_limit_mb = 512
cfg.stitch.pyramid.levels = 5
cfg.stitch.pyramid.scale = 0.5
cfg.stitch.phase.threshold = 0.12
cfg.stitch.rotation.enabled = True
cfg.stitch.rotation.max_angle = 10
cfg.stitch.drift.enabled = True
cfg.quality.mode = "report"
cfg.quality.min_focus = 35
cfg.quality.min_focus_ratio = 0.25
cfg.quality.max_clipped_pct = 5
cfg.quality.duplicate_mae = 1.5
cfg.runtime.auto_threads = True
cfg.runtime.simd = "auto"
cfg.runtime.timings = True
cfg.configure("resize", width=512, height=512, mode="area")
cfg.remember_camera("C1")
cfg.remember_camera("C2", mars.Config("fast"))
cfg.save("camera_config.json")

camera = mars.Config.load("camera_config.json").for_camera("C1")
rgb = camera.run(raw)
print(camera.timings)
preview = camera.call("resize", rgb)
panorama, report = camera.stitch_frames(frames)
print(camera.timings)
```

`balanced` preserves the previous defaults. `custom` starts with the same values. `fast` uses EA, fewer AWB samples, no post stages and no drift correction. `quality` uses RCD, more AWB samples, two-band blending, rotation checks and quality reporting. These are presets, with no automatic guarantee of better results. Use `cfg.reset("balanced")` to clear overrides while retaining camera snapshots. See `cfg.ranges()` and `cfg.operations()` for accepted settings and signatures.

With `cfg.runtime.reuse_buffers = True`, call `cfg.workspace.buffer_bytes()` between frames for retained RAW, demosaic, output and post buffer sizes. `cfg.workspace.reset()` drops those references without invalidating frames held by the caller. An explicit `workspace=ws` uses that workspace instead. A concurrent run, reset, inspection or buffer request on a busy workspace raises `RuntimeError`. The counters exclude native per-worker scratch, allocator caches and external references.

Use one config per concurrent camera. `with cfg.active():` applies only native overrides on the current thread and workers for synchronous calls. Avoid awaiting inside that scope. `cfg.pipeline()` captures ISP settings at that moment. Call `cfg.run()` for live settings and timings. `reuse_buffers=True` allows subsequent calls to overwrite previous output. Copy frames before retaining them. `threads=0` inherits the global limit. `scalar` disables the library's AVX2 dispatch on x86-64. NEON, compiler vectorization and FFT dispatch are independent.

### Packed Bayer and RGB paths

`cfg.runtime.fuse_color` defaults to true. RGB8 white balance reads bytes directly. Rust widens one row per worker for color finishing and optionally neutralizes clipped pixels before shading. The correction retains float precision until the output LUT. A linear hook keeps the full float32 image. Set `cfg.runtime.fuse_color = False` for a color-stage comparison. The existing direct RGB16 path stays active when neutralization is off.

Bayer8 defect correction can write bytes directly when it is the last RAW operation at an 8-bit white level. Direct calls can request `mars.correct_defect_pixels(raw, 255, keep_u8=True)`. Older libraries fall back to float32. Reusable workspaces alternate the two output buffers during postprocessing. Copy any results you need before processing the next frame.

### Streaming and the pipeline memory budget

```python
cfg = mars.Config("balanced").set_bit_depth(10)
cfg.runtime.threads = 8
cfg.runtime.memory_limit_mb = 40
cfg.runtime.legacy_malvar = False
cfg.runtime.fuse_demosaic = True
cfg.runtime.inplace_post = True
cfg.isp.sharpen.enabled = True
plan = cfg.memory_plan(raw)
print(plan["peak_stage"], plan["peak_bytes"], plan["threads"], plan["tile_size"])
if plan["fits"]:
    rgb = cfg.run(raw)
```

Malvar 5×5 uses the same distance-two weights in scalar, AVX2 and NEON code. To reproduce earlier SIMD output, set `cfg.runtime.legacy_malvar = True` with `simd = "auto"` and the same CPU backend. Use `cfg.run(raw)` or call `mars.demosaic(raw, "RGGB", method="malvar5x5")` inside `with cfg.active():`. Scalar pixels retain their original values. Older DLLs without `mars_isp_swap_legacy_malvar_v1` always use their original formulas.

For 16-bit storage including Bayer10, Malvar can compute only the rows sampled for AWB and finish the full frame in short strips. This path requires a sampling stride of at least two, color fusion, a matching DLL, no linear hook and normal color output. The RGB8 chroma and fringe pair can reuse the output by retaining boundary rows. With `runtime.inplace_post = True`, the pipeline also flips its own RGB8 or RGB16 output in place when the DLL supports it and no post hook is set. This saves one RGB buffer when no other stage needs a second output. With `runtime.reuse_buffers = True`, copy any frame you need to keep before the next call. The public `flip_rgb` function still returns a separate output by default. Switch off `fuse_demosaic` and `inplace_post` to compare with the original processing path.

`memory_plan(raw)` reports estimated active image bytes per stage, including the output and reusable buffers. The default budget of zero disables preflight. With a positive budget, `run` can shrink Bayer NR and sharpening strips and reduce the native thread limit for one call. If no plan fits it raises `MemoryError` before in-place RAW edits. Estimates exclude caller-owned input, calibration data, hooks, inactive caches, stacks, Python and allocator overhead. Process RSS may exceed the budget.

### Local filters and scratch memory

Bayer radius 1–8 counts samples of the same CFA phase, separated by two pixels. The default 2 gives a 5×5 window per phase. Sharpening radius 1–64 counts RGB pixels. The default 1 gives a 3×3 box. The detail threshold is a fraction of full scale, independent of 3×3 spike suppression. Set `spike_thresh=0` to disable spike suppression.

For direct calls to these two filters, `tile_size` caps the number of full-width output rows per strip and `memory_limit_mb` caps temporary image buffers per invocation in MiB. Zero removes that limit. The budget excludes input, output, worker stacks, allocator overhead and other stages. A budget too small for one strip with halo raises `MemoryError`. Strips trade throughput for memory. `runtime.auto_threads=True` selects `threads=0`. Use a matching v2 filter build for custom options.

### Frame quality before stitching

`mars.stitch.frame_quality(frames)` audits a nonempty sequence of matching uint8 gray, RGB or RGBA frames (at least 3×3). Each row lists the original index, acceptance decision, all reasons and measurements. In `stitch_pyramid_with_report`, `quality="off"` preserves the old behavior, `"report"` retains all frames and `"filter"` skips flagged frames before registration. Pass screening thresholds in `quality_options`. The latter two modes return one row per source, with nested `quality` and `skipped` status. If registration fails, `FrameQualityError.report` retains the audit. Review the thresholds for your camera and scene before enabling filtering.

### Small rotation and 360° seam closure

`mars.stitch.estimate_rotation(reference, moving, dx=0, dy=0)` estimates the relative angle in the sign convention of `mars.rotate`. Give the approximate canvas origin of the second frame. The common area must span at least 32 pixels on the shorter side and 64 on the longer one. `correct_tilt` returns the corrected frame and report. Use `correct_rotation=True` in `stitch_pyramid_with_report` for incremental correction with a second correlation check.

For an already unwrapped turn with repeated content at the ends, `mars.stitch.close_panorama(strip, min_overlap=32, max_overlap=64)` returns one period plus a report. It searches for a unique overlap by ZNCC, removes transverse drift and feathers the seam. Inputs are matching uint8 gray, RGB or RGBA. No projection conversion is performed.

### Pyramid registration for panoramas

Use `mars.stitch.align_pyramid(frames)` for a placement report or `mars.stitch.stitch_pyramid_with_report(frames)` for the panorama and report. Frames must be matching uint8 gray, RGB or RGBA strips of at least 16×16 in forward order. Use `axis="vertical"` for downward motion. Pair estimates describe frame origins on the canvas. A coarse phase estimate seeds a local search at increasing resolutions. Low phase confidence or failed verification triggers a broader ZNCC search (optional `fallback="sad"`). Flat, tied or insufficiently correlated matches can raise ValueError with the failing frame index. With `correct_drift=True`, additional overlapping pairs two frames apart constrain a least-squares fit. Only final origins are rounded to integer pixels for rendering.

### Phase correlation

`dx, dy, confidence = mars.phase_correlate(reference, moving, window=False)` measures motion from the first image to the second, positive right and down. Negate both values to align the second image to the first. Inputs must match in shape and dtype (gray or RGB, uint8/uint16/float32, at least 8×8). Translation wraps into [−size/2, size/2) on each axis. Enable the Hann window for nonperiodic edges. Confidence is the normalized gap between the main peak and its strongest competitor outside a wrapped 5×5 neighborhood. It ranges from 0 to 1. Treat low scores as ambiguous. Flat inputs return three zeros.

### Image quality and seam diagnostics

`mars.mse(a, b)`, `mars.psnr(a, b)` and `mars.ssim(a, b)` accept matching uint8, uint16 or float32 images with one to four channels. All channels count equally. PSNR and SSIM default to a data range of 255, 65535 or 1 respectively. Pass `data_range=1023` for 10-bit values stored in uint16. Identical images have infinite PSNR. SSIM averages valid 7×7 uniform windows with sample covariance, K1=0.01 and K2=0.03. Each dimension must be at least seven pixels.

Use `mars.seam_metrics(a, b)` on aligned grayscale or RGB overlap strips. It returns signed brightness bias (b minus a), MAE, RMSE and the mean absolute difference of horizontal and vertical first differences. All values use input units. An RGB sample is converted to 0.299R + 0.587G + 0.114B.

### Linear RGB before tone mapping

`mars.apply_linear_rgb(rgb, gains, matrix, exposure=0.85, white_level=1023)` returns packed float32 RGB in input units. Supply linear RGB, three gains and a row-major 3×3 matrix. White defaults to 255 for uint8, 65535 for uint16 and 1 for float32. WB, highlight-protected CCM and exposure each clip to the white level. As in still finish, multipliers within 1e-6 of unity are skipped. Pass a separate float32 buffer via `out=` to reuse memory. In `IspPipeline`, `exposure_ev` adjusts manual or automatic lift by a factor of 2**EV before the LUT.

### Color spaces

Use `rgb_to_xyz`, `rgb_to_yuv` and `rgb_to_lab` with packed H×W×3 sRGB in RGB order. Integer inputs use the full uint8 or uint16 range. Float32 RGB is clipped to [0, 1]. Outputs are float32. XYZ has D65 white (x=0.3127, y=0.3290, Y=1). Lab uses this same white and unscaled L*, a*, b*. Full-range YUV uses encoded RGB, BT.601 luma, U=0.492(B−Y) and V=0.877(R−Y) without chroma offsets.

The inverse functions `xyz_to_rgb`, `yuv_to_rgb` and `lab_to_rgb` clip to the sRGB gamut and default to normalized float32. Pass `dtype="uint8"` or `dtype="uint16"` for integer output. `delta_e76` takes two matching Lab images and returns H×W float32 distances. All seven functions accept separate packed `out=` storage and reject nonfinite inputs. Discard the output buffer after an error.

### Packed array operations

The functions below take H×W or H×W×C images (1–4 channels, native U8/U16/F32). Strided NumPy inputs are packed if necessary. Except for `bincount`, they accept a separate writable, aligned, contiguous `out=` with the exact result shape and dtype. Source buffers must remain valid during the call.

```python
mask = mars.in_range(image, 16, 235, strict=True)
preview = mars.where(mask, image, 0).normalize()
shifted = preview.roll(8, axis=1)
pair = mars.concatenate([preview, shifted], axis=1)
```

| Function | Behavior |
|---|---|
| `where(mask, x, y)` | A nonzero U8 or boolean mask selects x. H×W selects whole pixels. Same-shape masks select individual samples. Use matching images or scalars. |
| `clip(src, lo, hi)`, `normalize(src, lo=0, hi=None)` | Preserve dtype. Normalize stretches global extrema to the requested limits, defaulting to the integer maximum or 1.0. Constants map to lo. |
| `diff(src, axis=-1)` | First differences along an axis of length ≥2. Unsigned subtraction wraps. |
| `cumsum(src, axis=None)`, `roll(src, shift, axis=None)` | One axis or flattened C order. Roll keeps the shape. Integer prefix sums use U64, floating sums use F32. |
| `bincount(src, minlength=0)` | Flattened U8/U16 counts as U64, at least minlength bins. |
| `interp(src, xp, fp)` | F32 linear interpolation with finite increasing knots, constant endpoint extension and NaN propagation. |
| `stack(inputs, axis=0)`, `concatenate(inputs, axis=0)` | Insert a new axis or join on an existing axis. Stack grayscale planes on axis=-1 to make RGB. |
| `copy_contiguous(src)` | Always return independent packed storage. |

With Image inputs, vectors, U64 accumulators and shapes outside the image layout return a typed buffer with `.shape`, `.dtype` and `.buffer`. NumPy inputs return arrays.

### Image statistics

Use the matching native build with `mars_isp_statistics_v2`. Both `image.statistics(...)` and `mars.statistics(src, ...)` accept native uint8/uint16/float32 images. The latter also accepts NumPy arrays. Use H×W or H×W×C with 1–4 channels.

```python
stats = image.statistics(percentiles=(1, 50, 99))
print(stats["mean"], stats["std"], stats["percentiles"])
```

The default combines all samples. With `per_channel=True` the result is a tuple of dictionaries in channel order. Each includes `count`, `count_nonzero`, `sum`, `min`, `max`, `mean`, `var`, `std` and linearly interpolated `percentiles` in request order. Add `histogram=True` for a uint64 memoryview per group. Use `roi=(x, y, width, height)` and a full-image H×W uint8 or boolean `mask` to select nonzero pixels inside the rectangle. Variance divides by count minus `ddof` (default 0). Empty selections and invalid divisors raise ValueError.

Select scalar results with `fields=("mean", "std")`. Use `fields=()` for just percentiles or a histogram. Histograms require integer input. Float32 reductions reject selected NaN and infinity unless `nonfinite="omit"` is set. Omissions apply per sample. Float percentiles sort a temporary copy of selected values. For `argmin` and `argmax`, ties choose the first flat index in the original image, or the first pixel index per channel. The functions `sum`, `mean`, `var`, `std`, `count_nonzero`, `argmin`, `argmax`, `median`, `percentile` (0–100) and `quantile` (0–1) are also available on Image and at module level.

### Key Features

- **Fast Bayer Demosaicing (`uint8` / `uint16`, RGGB / BGGR / GRBG / GBRG)**:
  - **Edge-Aware 3×3** (`method="ea"`) — real-time streaming & preview (AVX2 + NEON + MT)
  - **Malvar-He-Cutler 5×5** (`method="malvar5x5"`) — high-quality linear demosaic (AVX2 + NEON + MT)
  - **RCD** (`method="rcd"`) — Ratio-Corrected Demosaicing for fine detail (AVX2 + NEON + MT)
  - **AHD** (`method="ahd"`) — Adaptive Homogeneity-Directed demosaicing (AVX2 + NEON + MT)
- **RAW & RGB ISP Filters**:
  - **Hot-pixel & Defect Pixel Correction** (`hotpix_cfa`, `correct_defect_pixels`, `build_defect_map`) — 8-neighbor median + MAD outlier rejection and static defect maps with optional zero-alloc `out=` buffer reuse
  - **RAW Bayer denoising** (`denoise_bayer`) — variance-stabilized Anscombe transform + 5×5 range-weighted bilateral filter
  - **Black-level estimation & subtraction** (`estimate_cfa_black`, `black_level`) — configurable outer rim or full-frame (`rim_frac <= 0`) per-CFA estimation
  - **2D Lens Shading Correction & Radial Shading** (`lsc_mesh`, `radial_shade`, `mask_ring`) — per-channel bilinear gain mesh for Bayer (4ch) or RGB (3ch)
  - **Luma despeckle & sharpen** (`sharpen_y`) — 3×3 spike median suppression + unsharp mask on luminance
  - **Fused RGB finishing** (`finish_still_rgb`, `apply_preview`, `bayer8_stream_color`, `srgb_lut`) — single-pass white balance, 3×3 CCM, radial shading, lift/gamma/shoulder/sRGB LUT
  - **Configurable AWB, Defringe & Chroma NR** (`auto_wb_lift`, `neutralize_clipped`, `defringe`, `denoise_chroma`) — full C-ABI config structs (`DefringeConfig`, `ChromaDenoiseConfig`, `AutoWbConfig`)
  - **Declarative Pipeline & Presets** (`IspPipeline.standard()`, `IspPipeline.fisheye()`, `IspWorkspace`, `apply_step`)
  - **Packed 10-bit Bayer unpacking & 2×2 cell downsampling** (`unpack_mono10`, `bayer_cells`)
- **Geometry, Optics, Stitching & Spatial/Temporal Filters**:
  - `remap`, `resize` (exact Q12 fractional `INTER_AREA` & bilinear, 1/3/4 channels), `rotate` (1/3/4 channels), `polar_unwrap`, `align_sad`, `blend_feather`
  - **Core & strip stitching** (`mars_isp.stitch`): `stitch_fixed`, `stitch_sad`, `stitch_placed`, `stitch_vertical_seam` (parallel DP minimum-error seam), `stitch_halves`, `stitch_halves_with_report`, `align_halves`, `estimate_halves_tilt`
  - **Fisheye & Borehole 360° map builders** (`build_fisheye_undistort_maps`, `build_borehole_unwrap_maps`, `build_borehole_wall_maps`)
  - `gaussian_blur`, `sobel`, `erode`, `dilate`, `richardson_lucy`, `noise_sigma`, `temporal_denoise_bgra`
- **RAW Stacking, DNG, Encoding & Streaming**:
  - `RawStacker` (trimmed-mean), `write_dng` (scalar or 2×2 CFA `black_level`, `color_matrix`, `as_shot_neutral`, `camera_make`, `illuminant`, `orientation`)
  - Cross-platform parallel Rust JPEG/PNG (`encode_jpeg`, `save_jpeg`, `encode_png`, `save_png`, `encode_png16_gray`, `compress_strip_bgr`) with `Gray8`/`RGB8`/`RGBA8`/`RGB16`/`RGBA16`, adaptive PNG row filtering (`level >= 6`), multi-IDAT streaming, and `pHYs`/JFIF DPI metadata
  - `PlanePool` (reusable `uint8`/`uint16` 2D/3D buffers) and `LatestFramePipeline`
- **USB3 Vision / GenICam Capture & Runtime Control**:
  - Linux `libaravis-0.8` (`AravisBackend`, `AravisCamera`, `NativeBayerStream`) with 8/10/12-bit Bayer & `Mono8`/`Mono10`/`Mono12`, аnd `reverse_x`/`reverse_y`
  - Windows GenTL / Harvesters (`GentlAravis`, `discover_cti_files`, `register_cti_dirs`)
  - Reusable Rust `WorkerPool` (zero per-call thread spawn overhead), thread control (`set_num_threads`, `get_num_threads`, `MARS_ISP_THREADS`), runtime diagnostics (`info()`, `simd_caps()`, `__version__`), `strict=True` error mode, and PEP 561 typing (`py.typed`)

---

### Performance Benchmarks (20 MP, `5472×3648` `uint16`)

#### 1. Desktop (`Windows x86_64`, AVX2 + Multi-threading) vs OpenCV / Scalar

| Operation | Baseline (OpenCV / Scalar) | `mars-isp` (AVX2 + MT) | Speedup |
| :--- | :--- | :--- | :--- |
| **Hot-pixel removal on Bayer CFA** (`uint16`) | 107.2 ms *(OpenCV `medianBlur` + NumPy)* | **19.0 ms** | **5.6× faster** |
| **Hot-pixel removal on Bayer CFA** (`uint8`) | 95.4 ms *(OpenCV `medianBlur` + NumPy)* | **13.7 ms** | **7.0× faster** |
| **RAW Bayer denoising** (Anscombe 5×5) | 1005.8 ms *(OpenCV `fastNlMeansDenoising`)* / 2842.2 ms *(scalar)* | **80.8 ms** | **12.4× vs OpenCV** *(35.2× vs scalar)* |
| **2D Lens Shading Correction** (17×17 mesh) | 347.7 ms *(single-thread scalar)* | **14.5 ms** | **24.0× faster** |
| **Luma despeckle + sharpen** | 262.3 ms *(scalar)* | **57.1 ms** | **4.6× faster** |
| **Demosaic: AHD** (Adaptive Homogeneity) | 378.8 ms *(scalar)* | **137.3 ms** | **2.8× faster** |
| **Demosaic: Malvar-He-Cutler 5×5** | 9.6 ms *(scalar)* | **6.1 ms** | **1.57× faster** |
| **Demosaic: Edge-Aware 3×3** | — | **4.5 ms** | — |
| **Demosaic: RCD** | 49.5 ms *(scalar)* | **49.1 ms** | ~1.0× |

#### 2. Raspberry Pi (`aarch64`, 4 cores, ARM64 NEON + Multi-threading)

| Operation | Previous (Scalar / No NEON) | `mars-isp` (NEON + MT) | Speedup on Pi |
| :--- | :--- | :--- | :--- |
| **2D Lens Shading Correction** (17×17 mesh) | 436.9 ms | **50.2 ms** | **8.7× faster** |
| **Hot-pixel removal on Bayer CFA** (`uint16`) | 442.2 ms | **71.4 ms** | **6.2× faster** |
| **Luma despeckle + sharpen** | 622.9 ms | **110.3 ms** | **5.6× faster** |
| **RAW Bayer denoising** (Anscombe 5×5) | 1225.1 ms | **298.3 ms** | **4.1× faster** |
| **Demosaic: Malvar-He-Cutler 5×5** | 40.7 ms | **25.1 ms** | **1.62× faster** |
| **Demosaic: AHD** | 1543.7 ms | **1040.2 ms** | **1.48× faster** |
| **Demosaic: RCD** | 262.3 ms | **249.8 ms** | **1.05×** |
| **Demosaic: Edge-Aware 3×3** | 27.0 ms | **25.7 ms** | ~1.0× *(NEON already enabled)* |

> **Why is Rust faster than Python + OpenCV here?**
> - **Single memory pass instead of 5–10**: At 20 MP (40–120 MB per frame), RAM bandwidth is the bottleneck. Python+OpenCV pipelines allocate multiple intermediate arrays (`astype(int32)`, masks, temporary buffers), whereas `mars-isp` runs in-place in CPU registers.
> - **Specialized kernels**: Fixed-size branchless sorting networks (8/9-element medians) and SIMD `fast_exp_neg` replace general-purpose OpenCV routines.
> - **Zero Python/NumPy overhead** across multi-threaded row bands.

#### 3. Pipeline, Zero-Alloc `uint16`, Geometry & 4K Encode Benchmarks (`v0.10.2`, `tests/bench_mars_isp.py`)

Measured on `5472×3648` (`19.96 MP`) and `3840×2160` (`4K`), ABI v4 (`python tests/bench_mars_isp.py`):

| Operation | Desktop (`x86_64` AVX2) | Mini-PC (`x86_64` AVX2) | RPi (`aarch64` NEON) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`black_level` (`20 MP u16`)** | **1.90 ms** | **5.64 ms** | **13.07 ms** | Native AVX2 / NEON + WorkerPool |
| **`auto_wb_lift` (`20 MP u16`)** | **0.71 ms** | **1.57 ms** | **2.49 ms** | Direct `u16` path, no `f32` cast |
| **`finish_still_rgb` (`20 MP u16→u8`)** | **10.39 ms** | **22.80 ms** | **40.04 ms** | Fused WB + CCM + LUT |
| **`IspPipeline.run` (`20 MP noise + ws`)** | **67.34 ms** | **164.11 ms** | **313.26 ms** | Full zero-alloc Bayer→sRGB pipeline |
| **`IspPipeline.run` (`20 MP realistic + ws`)** | **45.41 ms** | **106.54 ms** | **215.56 ms** | Gradients + edges + 0.1% hot pixels |
| **`dpc` (`20 MP u16`, 0.1% hot)** | **4.27 ms** | **7.72 ms** | **14.43 ms** | Pure `u16` SIMD + branchless `median9_u16` |
| **`frame_stats` (`20 MP u16`)** | **1.80 ms** | **6.33 ms** | **7.49 ms** | Single-pass histogram / exposure stats |
| **`remap` (`20 MP u8`, fast Q8)** | **30.73 ms** | **79.60 ms** | **93.13 ms** | Fixed-point Q8 bilinear warp |
| **`polar_unwrap` (`4096×1400 u8`, Q8)** | **15.56 ms** | **33.39 ms** | **141.38 ms** | Borehole 360° fisheye unwrap |
| **`resize` (`20 MP → 1080p u8`, Q12 `area`)** | **6.25 ms** | **21.06 ms** | **23.28 ms** | Exact fractional Q12 `INTER_AREA` |
| **`encode_png` (`4K realistic`, `lvl=1` / `lvl=9`)** | **12.28 / 17.14 ms** | **20.16 / 70.72 ms** | **37.66 / 57.88 ms** | Adaptive AVX2 `lvl=9` shrinks `2.42 MB → 0.04 MB` |
| **`encode_png` (`4K noise`, `lvl=1` / `lvl=9`)** | **31.24 / 30.31 ms** | **107.29 / 212.03 ms** | **151.20 / 252.62 ms** | Multi-IDAT + stored-block fast path for incompressible noise |
| **`encode_png` (`12.3 MP real camera`, `lvl=9`)** | **326.71 ms** | — | — | `zlib-rs` tuned (`max_chain=256`); **21.6× faster** than Pillow (`7066.5 ms`) |
| **`compress_strip_bgr` (`4K noise`, `lvl=1`)** | **15.48 ms** | — | — | Fused AVX2 BGR→RGB Sub + parallel deflate |
| **`encode_jpeg` (`4K noise`, `q=85`)** | **19.86 ms** | **50.08 ms** | **59.42 ms** | 2D AVX2 AAN DCT + SWAR BitWriter + DRI/RST |

#### 4. Classical CV (`mars_isp` vs OpenCV `cv2` / Pillow / NumPy, `Windows x86_64` AVX2)

Measured on `5472×3648` (`19.96 MP`) and `1920×1080` (`1080p`), `tests/bench_mars_isp.py`:

| Operation | `mars_isp` | `cv2` (OpenCV) | `Pillow` / `NumPy` | Speedup vs `cv2` |
| :--- | ---: | ---: | ---: | ---: |
| **`clahe` (`20 MP gray u8`, `8×8`)** | **17.63 ms** | 18.58 ms | — | **1.05×** |
| **`median_blur` (`20 MP gray u8`, `k=3`)** | **2.97 ms** | 7.67 ms | 1903.91 ms *(Pillow)* | **2.58×** *(~641× vs Pillow)* |
| **`threshold` (`20 MP gray u8`, Otsu)** | **4.90 ms** | 11.24 ms | — | **2.29×** |
| **`in_range` (`20 MP rgb u8`)** | **22.06 ms** | 24.12 ms | 626.67 ms *(NumPy)* | **1.09×** *(28.4× vs NumPy)* |
| **`copy_masked` (`20 MP rgb u8`)** | **7.51 ms** | 8.90 ms | — | **1.19×** |
| **`laplacian` (`20 MP gray u8`)** | **10.67 ms** | 11.21 ms | — | **1.05×** |
| **`filter2d` (`20 MP gray u8`, `3×3`)** | **4.76 ms** | 9.14 ms | — | **1.92×** |
| **`integral` (`20 MP gray u8`, `u64` out)** | **21.26 ms** | 23.53 ms | 467.50 ms *(NumPy)* | **1.11×** *(22.0× vs NumPy)* |
| **`match_template` (`1080p` vs `128×128`)** | **37.35 ms** | 51.18 ms | — | **1.37×** |
| **`gaussian_blur` (`20 MP gray u8`, `σ=1.5`)** | **18.68 ms** | — | 395.53 ms *(Pillow)* | *(21.2× vs Pillow)* |
| **`erode` / `dilate` (`20 MP gray u8`, `k=3`)** | **2.20 / 2.25 ms** | — | — | Single-pass AVX2 3×3 min/max |

### Tests & Benchmarks

- [Native before/after timings and reproduction commands](BENCHMARKS.md) for 1080p and 20 MP. Run `python tests/bench_native.py --help` for options. No NumPy required.

- **Rust unit tests:** `cargo test --lib` (**36 passed, 0 failed**)
- **Python test suite:** `python -m pytest -q` (**32 passed, 1 skipped** on Windows; Aravis capture tests run on Linux with `MARS_ISP_TEST_FAKE_ARAVIS=1`):
  - `tests/test_pipeline.py` — demosaicing (`ea`, `malvar5x5`, `rcd`, `ahd`), Bayer filters, `finish_still_rgb`, `IspPipeline`, `IspWorkspace`, PNG/JPEG/DNG encoding, `RawStacker`
  - `tests/test_optics.py` — `remap`, `resize`, `rotate`, `polar_unwrap`, `align_sad`, `blend_feather`, fisheye & borehole 360° map builders
  - `tests/test_extensions.py` — `defringe`, `denoise_chroma`, `auto_wb_lift`, `neutralize_clipped`, `gaussian_blur`, `sobel`, `erode`, `dilate`, `richardson_lucy`, `noise_sigma`
  - `tests/test_config_and_hygiene.py` — `__version__`, `abi_version()`, `simd_caps()`, `set_num_threads()`, ABI v4 config structs
  - `tests/test_aravis.py` — Linux `libaravis-0.8` discovery and capture
- **20 MP Performance Benchmark:** `python tests/bench_mars_isp.py`

---

## Русский

### Профили камер и настройки обработки

Понадобится сборка с функцией `mars_isp_swap_options_v1`. После установки значения можно менять между кадрами без пересборки. В примере `raw` — кадр Bayer, `frames` — последовательность перекрывающихся кадров. [Таблица настроек и функций](CONFIG_AUDIT.md).

```python
import mars_isp as mars

cfg = mars.Config("balanced")
cfg.set_bit_depth(10)
cfg.isp.exposure_ev = 1.5
cfg.isp.awb.enabled = True
cfg.isp.sharpen.enabled = True
cfg.isp.sharpen.amount = 0.8
cfg.isp.sharpen.radius = 3
cfg.isp.sharpen.threshold = 0.02
cfg.enable_step("bayer_nr")
cfg.isp.denoise.radius = 5
cfg.isp.denoise.strength = 0.8
cfg.runtime.tile_size = 256
cfg.runtime.memory_limit_mb = 512
cfg.stitch.pyramid.levels = 5
cfg.stitch.pyramid.scale = 0.5
cfg.stitch.phase.threshold = 0.12
cfg.stitch.rotation.enabled = True
cfg.stitch.rotation.max_angle = 10
cfg.stitch.drift.enabled = True
cfg.quality.mode = "report"
cfg.quality.min_focus = 35
cfg.quality.min_focus_ratio = 0.25
cfg.quality.max_clipped_pct = 5
cfg.quality.duplicate_mae = 1.5
cfg.runtime.auto_threads = True
cfg.runtime.simd = "auto"
cfg.runtime.timings = True
cfg.configure("resize", width=512, height=512, mode="area")
cfg.remember_camera("C1")
cfg.remember_camera("C2", mars.Config("fast"))
cfg.save("camera_config.json")

camera = mars.Config.load("camera_config.json").for_camera("C1")
rgb = camera.run(raw)
print(camera.timings)
preview = camera.call("resize", rgb)
panorama, report = camera.stitch_frames(frames)
print(camera.timings)
```

| Профиль | Изменения |
| --- | --- |
| `balanced` | Прежние значения по умолчанию |
| `custom` | Стартовые значения как у `balanced`, для собственных настроек |
| `fast` | EA, 20 000 целевых отсчётов AWB, без постобработки и коррекции дрейфа, грубый уровень до 64 пикселей |
| `quality` | RCD, 160 000 целевых отсчётов AWB, радиус поиска 4, двухполосное смешивание, проверка поворота и отчёт качества |

- `cfg.ranges()` показывает допустимые значения, `cfg.operations()` — сигнатуры. `cfg.reset("balanced")` сбрасывает текущие настройки и сохраняет снимки камер. После изменения копии из `for_camera` повторите `remember_camera` перед сохранением общего файла.
- `raw_steps` и `post_steps` задают порядок. Явно указанный шаг выполняется и без автоматического добавления. Для выключения используйте `cfg.enable_step("sharpen_y", False)`. Выключение `flip`, `mask_ring` и `black_level` этим методом сбрасывает и соответствующие параметры. Карты и обработчики передаются в `cfg.run(raw, defect_map=..., linear_hook=...)`.
- `cfg.set_bit_depth(12)` устанавливает уровень белого 4095. Упакованные данные нужно предварительно распаковать. Отключение AWB задаёт единичные коэффициенты каналов. Для фиксированного усиления задайте также `cfg.isp.lift = 1.0`.
- `levels=0` выбирает глубину автоматически. Положительное число ограничивает её сверху с учётом исходного уровня, размеров и перекрытия. `quality.mode` принимает `off`, `report` или `filter`. Для отдельных этапов есть `cfg.frame_quality`, `cfg.phase_correlate`, `cfg.align` и `cfg.close_panorama`.
- `cfg.pipeline()` создаёт снимок ISP. Для живых изменений используйте `cfg.run`. `cfg.timings` содержит миллисекунды последнего вызова. Объединённые операции измеряются вместе. `cfg.configure` задаёт аргументы одноимённого `cfg.call`. Явные аргументы имеют приоритет.
- Между кадрами `cfg.workspace.buffer_bytes()` показывает объём сохранённых буферов в байтах по этапам, а `cfg.workspace.reset()` освобождает ссылки на них. Кадры, на которые у вас остались ссылки, сохраняются. При явном `workspace=ws` вызывайте эти методы у `ws`. Пока кадр обрабатывается, второй запуск, сброс и запрос буферов того же workspace завершаются с `RuntimeError`. Временные массивы Rust и память аллокатора в счётчик не входят.
- Для каждой параллельной камеры создайте отдельный экземпляр. Блок `with cfg.active():` применяет нативные настройки к текущему потоку и его рабочим потокам. Внутри используйте синхронные вызовы без `await`. При `cfg.runtime.reuse_buffers = True` копируйте сохраняемые кадры до следующего запуска.
- `threads=0` наследует глобальный лимит. Режим `scalar` выключает выбор AVX2 библиотекой на x86-64. На NEON, автовекторизацию и внутреннюю реализацию FFT он не влияет.

### Объединение цветовых операций

```python
cfg = mars.Config().set_bit_depth(10)
cfg.runtime.fuse_color = True
cfg.runtime.reuse_buffers = True
cfg.runtime.timings = True
cfg.isp.do_neutralize_clipped = True
cfg.isp.green_clip_frac = 0.98
rgb = cfg.run(raw)
print(cfg.timings)
```

- По умолчанию Rust читает RGB8 для AWB напрямую. Для RGB8 и при коррекции пересветов RGB16 каждому рабочему потоку достаточно одной строки float32. Коррекция выполняется перед радиальной поправкой, балансом белого, CCM и LUT без промежуточного округления. В таймерах она входит в `neutralize+finish`.
- Для сравнения цветовых этапов установите `cfg.runtime.fuse_color = False`. Пользовательский обработчик `linear_hook` всегда получает целый кадр float32. Для RGB16 без коррекции пересветов сохранён прежний прямой путь. При отсутствии новых символов библиотека использует прежние операции.
- Если DPC завершает RAW-обработку Bayer8 с уровнем белого до 255.5, результат записывается сразу в uint8. Для отдельного вызова используйте `mars.correct_defect_pixels(raw, 255, keep_u8=True)`. Со старой DLL возможен возврат float32.
- При повторном использовании памяти постобработка чередует два буфера. Скопируйте кадр перед следующим вызовом, если его нужно сохранить. [Сравнение времени и пиковой памяти](BENCHMARKS.md).

### Поточная демозаика и бюджет памяти ISP

```python
cfg = mars.Config("balanced").set_bit_depth(10)
cfg.runtime.threads = 8
cfg.runtime.memory_limit_mb = 40
cfg.runtime.fuse_demosaic = True
cfg.runtime.inplace_post = True
cfg.isp.sharpen.enabled = True
plan = cfg.memory_plan(raw)
print(plan["peak_stage"], plan["peak_bytes"], plan["threads"], plan["tile_size"])
if plan["fits"]:
    rgb = cfg.run(raw)
```

Для Bayer10 в uint16 с демозаикой Malvar библиотека сначала формирует выборку RGB для AWB. Остальную демозаику и цветовую обработку Rust выполняет короткими полосами. Путь включается при шаге выборки не меньше двух, включённом `fuse_color`, отсутствии `linear_hook` и выключенном `raw_only`. Для RGB8 соседние этапы `chroma_nr` и `defringe` могут работать в одном буфере с сохранением граничных строк. Для сравнения с прежней реализацией отключите `fuse_demosaic` и `inplace_post`. Старые сборки автоматически используют доступные операции.

- `cfg.memory_plan(raw)` и `pipe.memory_plan(raw, white_level=1023)` возвращают оценку по этапам в байтах, пик, выбранное число потоков и высоту полосы. Ноль в `tile_size` означает обработку локальных фильтров целиком.
- При положительном `memory_limit_mb` конвейер учитывает одновременно используемые буферы изображений, результат и повторно используемые буферы. При необходимости он уменьшает высоту полос Bayer NR и резкости и ограничивает число потоков на время вызова. Если места недостаточно, `run` выдаёт `MemoryError` до изменения входного кадра. Ноль отключает предварительное ограничение.
- Это оценка для одного запуска. Входной массив пользователя, калибровочные данные, внешние обработчики, неактивные кэши, стеки, Python и накладные расходы аллокатора исключены. Рабочий набор процесса может быть больше. Для нескольких камер учитывайте сумму их бюджетов.
- На 3840 × 2160 с включённой резкостью и восемью потоками бюджет 40 МиБ даёт полосы по 293 строки. При 36 МиБ не помещаются одновременно исправленный Bayer16 и выходной RGB8. Фактическое время и память процесса см. в [замерах](BENCHMARKS.md).

### Радиусы фильтров и память

- `isp.denoise.radius` от 1 до 8 задаёт радиус в отсчётах одного цвета Bayer с шагом два пикселя. По умолчанию 2 даёт окно 5×5 на каждой из четырёх фаз. Для включения нужен шаг `bayer_nr`. При силе 0 этап пропускается. Старые JSON с `bayer_nr_strength` загружаются автоматически.
- `isp.sharpen.radius` от 1 до 64 задаёт радиус размытия в пикселях RGB. По умолчанию 1 даёт окно 3×3. При `threshold=0.02` усиление применяется, если модуль разницы с размытой яркостью превышает 2% полной шкалы. Подавление выбросов 3×3 работает отдельно и отключается через `spike_thresh=0`.
- При прямом вызове этих двух фильтров `tile_size` ограничивает число выходных строк в полосе на всю ширину кадра. `memory_limit_mb` ограничивает временные буферы изображений одного вызова в МиБ. Вход, выход, стеки, накладные расходы аллокатора и другие этапы сюда не входят. Ноль отключает соответствующее ограничение. Если даже одна строка с полями не помещается, возникает `MemoryError`. Полосы экономят память ценой скорости.
- `runtime.auto_threads=True` выбирает `threads=0`. Для новых настроек фильтров требуется сборка с символами v2. Прямые вызовы `mars.sharpen_y` и `mars.denoise_bayer` меняют переданный буфер на месте.

### Контроль кадров перед сшивкой

```python
import mars_isp as mars

frames = [mars.imread(name) for name in ("a.png", "b.png", "c.png")]
options = dict(min_focus=20, min_focus_ratio=0.15, duplicate_mae=0, lookback=1)
for row in mars.stitch.frame_quality(frames, **options):
    print(row["source_index"], row["focus"], row["reasons"])

try:
    panorama, report = mars.stitch.stitch_pyramid_with_report(
        frames, quality="filter", quality_options=options
    )
except mars.stitch.FrameQualityError as exc:
    print(exc.report)
    raise
```

Вход — непустая серия одинаковых кадров uint8 в градациях серого, RGB или RGBA. Поддерживаются `Image` и массивы NumPy. Для отдельной проверки достаточно 3×3, для пирамидальной сшивки требуется минимум 16×16. Альфа-канал при оценке игнорируется.

| Режим сшивки | Поведение |
|---|---|
| `quality="off"` | По умолчанию. Сохраняет прежний формат отчёта и не запускает проверку. |
| `quality="report"` | Проверяет всю серию и передаёт все кадры на совмещение. |
| `quality="filter"` | До совмещения исключает кадры с причинами отбраковки. Исходные данные не изменяются. |

При включённой проверке на каждый входной кадр приходится строка с исходным индексом `source_index` от нуля, флагом `skipped` и словарём `quality`. Пропущенные кадры не получают координат. Если серия полностью отклонена или совмещение не удалось, отчёт доступен через `FrameQualityError.report`. После пропуска кадра перекрытия соседей может не хватить для сшивки.

| Причина | Условие по умолчанию |
|---|---|
| `low_focus` | Дисперсия лапласиана ниже `min_focus=20` или ниже `min_focus_ratio=0.15` от медианной резкости серии. |
| `overexposed` | Средняя яркость выше `max_mean=240` или доля пикселей яркостью от 250 выше `max_clipped_pct=10` процентов. |
| `underexposed` | Средняя яркость ниже `min_mean=15` или доля пикселей яркостью до 5 включительно выше `max_dark_pct=60` процентов. |
| `duplicate` | Средняя абсолютная разница цветовых отсчётов не превышает `duplicate_mae=0` при сравнении с последними `lookback=1` принятыми кадрами. |

Резкость считается через `focus_score` по всей яркостной плоскости. Для RGB яркость равна (77R + 150G + 29B + 128) с целочисленным делением на 256. Экспозиция проверяется без внешней рамки шириной один пиксель, как в `frame_stats(step=1)` на этой плоскости. Для медианы берутся кадры, прошедшие абсолютный порог резкости и проверку экспозиции. При пустой выборке действует только абсолютный порог. Поле `focus_threshold` показывает итоговую границу. Низкая детализация тоже снижает резкость, поэтому сначала проверьте пороги на своей серии. Для отключения относительного критерия задайте `min_focus_ratio=0`.

Сравнение с предыдущими кадрами выполняется без выравнивания. Поля `reference` и `mae` показывают индекс ближайшего по содержанию принятого кадра и среднее отличие. Значение `lookback=0` отключает проверку дублей. Положительный `duplicate_mae` допускает небольшие различия и может привести к пропуску кадров при медленном движении.

### Коррекция наклона и замыкание панорамы 360°

```python
import mars_isp as mars

first = mars.imread("first.png")
second = mars.imread("second.png")
fixed, tilt = mars.stitch.correct_tilt(first, second, dx=64, dy=0)
print(tilt["angle_deg"], tilt["phase_gap"], tilt["mad_deg"])

strip = mars.imread("unwrapped.png")
ring, seam = mars.stitch.close_panorama(
    strip, min_overlap=32, max_overlap=64, max_drift=4, axis="horizontal"
)
print(seam["overlap"], seam["drift"], seam["confidence"])
```

Используйте uint8 в градациях серого, RGB или RGBA. В расчёте яркости альфа-канал не участвует. Для `estimate_rotation` и `correct_tilt` параметры dx и dy указывают примерное положение начала второго кадра на холсте. Область перекрытия должна иметь минимум 32 пикселя по короткой стороне и 64 по длинной. Знак измеренного угла совпадает со знаком параметра `mars.rotate`. Коррекция поворачивает второй кадр на обратный угол вокруг его центра, сохраняя размеры и заполняя углы значением `border_value` (по умолчанию 0).

Используются фазовые сдвиги локальных фрагментов. `phase_gap` — средний отрыв пика для принятых фрагментов, `mad_deg` — медианное абсолютное отклонение оценок угла. Метод рассчитан на небольшие наклоны. Оценка за пределами ±5°, слабая текстура или большой разброс могут привести к отказу. Для серии включите `correct_rotation=True` в `stitch_pyramid_with_report`. Первый кадр задаёт ориентацию. Коррекция от 0,08° принимается, если повышает ZNCC. Поле `tilt_deg` показывает измеренный угол принятой поправки. По умолчанию этот режим отключён.

Для замыкания нужна развёртка одного оборота с повторяющейся областью в начале и конце. Диапазон поиска перекрытия задаётся в пикселях от 8 до половины длины развёртки. При `axis="vertical"` сравниваются верх и низ. Положительный `drift` означает, что повтор смещён вниз для горизонтальной развёртки или вправо для вертикальной. Rust ищет целочисленный сдвиг по ZNCC, распределяет поправку между концами, смешивает повтор по косинусной кривой и убирает дубликат. Поперечный размер уменьшается на абсолютную величину сдвига. При равных лучших оценках или ZNCC ниже `min_confidence` (по умолчанию 0,65) функция возвращает ошибку.

### Пирамидальная сшивка панорамы

```python
import mars_isp as mars

frames = [mars.imread(name) for name in ("a.png", "b.png", "c.png")]
panorama, report = mars.stitch.stitch_pyramid_with_report(
    frames, axis="horizontal", max_drift=8, fallback="zncc", correct_drift=True
)
for row in report:
    print(row["x"], row["y"], row["method"], row["confidence"], row["linked"])
```

Для расчёта одних координат используйте `mars.stitch.align_pyramid(frames)`. Кадры одного размера от 16×16, uint8, серые, RGB или RGBA. При поиске сдвига альфа-канал игнорируется. Порядок кадров — слева направо или сверху вниз (`axis="vertical"`). Координаты обозначают положение начала кадра на холсте относительно первого кадра. Поперечные координаты могут быть отрицательными. При сборке холст сдвигается к минимальным координатам.

- `min_overlap` задаёт минимальное перекрытие вдоль движения в пикселях. По умолчанию берётся четверть размера, минимум 8. `max_drift` ограничивает поперечный сдвиг соседних кадров.
- `phase_gap` показывает отрыв фазового пика на верхнем уровне пирамиды. При значении ниже `phase_threshold=0.15` или неудачной проверке запускается расширенный поиск ZNCC либо SAD. Результат проверяется по ZNCC (`confidence`, по умолчанию минимум 0,55). Если надёжное положение не найдено, функция выдаёт ошибку с индексом кадра от нуля.
- `dx`, `dy` — исходные попарные оценки. `x`, `y` — накопленные координаты после согласования методом наименьших квадратов. Поле `linked` отмечает дополнительную проверку с кадром через один. При отсутствии таких перекрытий поправки нет. `correct_drift=False` отключает согласование. Округление выполняется при отрисовке.

### Сдвиг двух кадров с субпиксельной точностью

```python
import mars_isp as mars

first = mars.imread("first.png")
second = mars.imread("second.png")
dx, dy, confidence = mars.phase_correlate(first, second, window=True)
```

Входы — одинаковые по размеру и типу изображения `Image` или массивы NumPy от 8×8, серые или RGB, uint8, uint16 либо float32. RGB переводится в яркость. Положительные dx и dy означают движение вправо и вниз от первого кадра ко второму. Для совмещения второго кадра с первым используйте противоположный сдвиг. По каждой оси результат циклический, от −N/2 включительно до N/2 исключительно. Смещение больше половины размера может выглядеть как движение в обратную сторону.

По умолчанию границы циклические. Для непериодических краёв и чёрных полей можно включить окно Ханна через `window=True`. Оценка `confidence` от 0 до 1 показывает разницу между главным пиком и сильнейшим пиком за пределами его окрестности 5×5 после нормирования по площади. Это показатель неоднозначности. Для однородных входов функция возвращает три нуля. Низкое значение требует проверки, особенно на повторяющихся узорах. Порог подбирайте на своей серии кадров.

Rust уточняет максимум по фазе низких частот. Вызывающий поток хранит FFT-планы и основные буферы для последнего размера кадра. Функция оценивает перенос по двум осям. Поворот и масштаб могут ухудшить результат.

### Качество изображения и шва

```python
import mars_isp as mars

# a и b — совмещённые области перекрытия одинакового размера
print(mars.mse(a, b), mars.psnr(a, b), mars.ssim(a, b))
print(mars.seam_metrics(a, b))
```

Метрики работают с `Image` и массивами NumPy одного типа и размера. MSE и PSNR учитывают все отсчёты, включая альфа-канал при его наличии. PSNR измеряется в дБ и равен +∞ для одинаковых изображений. У PSNR и SSIM параметр `data_range` по умолчанию равен 255 для uint8, 65535 для uint16 и 1 для float32. Для RAW10 в uint16 задайте 1023. SSIM усредняется по каналам и полным окнам 7×7 с равными весами, выборочной ковариацией и коэффициентами 0,01 и 0,03.

Для шва подайте два уже совмещённых фрагмента в градациях серого или RGB. Яркость RGB вычисляется как 0,299R + 0,587G + 0,114B. Поле `bias` показывает среднюю разницу яркости второго и первого фрагмента, `mae` и `rmse` — среднюю абсолютную и среднеквадратичную ошибки. Поле `gradient_mae` измеряет среднее абсолютное расхождение первых разностей по всем горизонтальным и вертикальным парам соседей. Постоянная добавка к яркости без отсечения даёт нулевую ошибку градиентов. На неё могут влиять сдвиг, шум и изменение контраста. Метрика сама не определяет причину расхождения.

### Линейный RGB до тоновой кривой

```python
import mars_isp as mars

# rgb10 — линейный RGB после демозаики с белой точкой 1023
ccm = ((1.25, -0.18, -0.07), (-0.08, 1.19, -0.11), (-0.04, -0.23, 1.27))
linear = mars.apply_linear_rgb(rgb10, (1.62, 1, 1.37), ccm, exposure=0.85, white_level=1023)
pipe = mars.IspPipeline(exposure_ev=-1)
```

Функция принимает `Image` или массив NumPy H×W×3. Результат — float32 в исходном масштабе без округления и LUT. По умолчанию уровень белого равен 255 для uint8, 65535 для uint16 и 1 для float32. Можно передать отдельный выходной буфер через `out=`. Rust ограничивает значения после баланса белого, CCM и умножения на `exposure`. Когда зелёный канал после баланса белого выше `highlight_threshold × white_level` (порог по умолчанию 0,70), CCM сохраняет как минимум исходные после баланса значения красного и синего каналов. Параметр `use_ccm=False` отключает и матрицу, и защиту светов.

В основном конвейере `exposure_ev` задаёт поправку в ступенях к автоматическому или ручному `lift`. При −1 EV множитель уменьшается вдвое. По умолчанию поправка нулевая. Режим `raw_only` пропускает этот этап.

### Цветовые пространства и ΔE

Вход — `Image` или массив NumPy H×W×3 в порядке RGB. Используется sRGB с нелинейным кодированием. Для uint8 и uint16 берётся весь диапазон типа, для float32 значения ограничиваются интервалом 0…1. Перед преобразованием линейного сенсорного RGB нужно применить соответствующее кодирование sRGB.

```python
import mars_isp as mars

rgb = mars.imread("photo.png")
lab = mars.rgb_to_lab(rgb)
restored = mars.lab_to_rgb(lab, dtype=rgb.dtype)
error = mars.delta_e76(lab, mars.rgb_to_lab(restored))
print(error.statistics(fields=("mean", "max"), percentiles=(95,)))
```

| Туда и обратно | Представление промежуточного кадра float32 |
|---|---|
| `rgb_to_xyz`, `xyz_to_rgb` | Линейное XYZ, белая точка D65 с x=0,3127, y=0,3290 и Y=1 |
| `rgb_to_lab`, `lab_to_rgb` | CIELAB с той же белой точкой D65. L* от 0 до 100, a* и b* со знаком. Адаптации к D50 нет |
| `rgb_to_yuv`, `yuv_to_rgb` | Полный диапазон Y от 0 до 1. Y=0,299R+0,587G+0,114B, U=0,492(B−Y), V=0,877(R−Y). Цветность со знаком, без смещения и субдискретизации |

Обратные функции ограничивают RGB диапазоном 0…1 и по умолчанию возвращают float32. Для целочисленного выхода укажите `dtype="uint8"` или `dtype="uint16"`. Округление до ближайшего целого, половины вверх. Функция `delta_e76` вычисляет евклидово расстояние между двумя кадрами Lab одинаковой формы и возвращает карту H×W float32. Она реализует CIE76. Цветовое пространство в самом буфере не хранится.

Все функции принимают отдельный непрерывный выходной буфер через `out=`. Неплотный вход NumPy при необходимости копируется. При NaN или бесконечности функция вызывает ValueError, содержимое `out` после ошибки использовать нельзя.

### Операции с массивами

Все функции работают с `Image` и массивами NumPy H×W или H×W×C (1–4 канала, uint8, uint16, float32). Для неплотных входов NumPy создаётся непрерывная копия. Сохраняйте доступ к исходным буферам до завершения вызова. Кроме `bincount`, функции принимают `out=` того же типа хранения, что и вход. Нужен отдельный выровненный непрерывный буфер результата с доступом на запись, точным типом и формой. При несовместимости возникает ValueError.

```python
import mars_isp as mars

rgb = mars.imread("photo.png")
r, g, b = mars.split_channels(rgb, strict=True)
mask = mars.in_range(g, 32, 220, strict=True)
selected = mars.where(mask, rgb, 0)
preview = selected.clip(16, 235).normalize()
pair = mars.concatenate([preview, preview.roll(8, axis=1)], axis=1)
pair.save("pair.png")
swapped = mars.stack([b, g, r], axis=-1)
```

- `where(mask, x, y)` выбирает x при ненулевой маске uint8 или bool. Маска H×W выбирает пиксели целиком, маска формы входа — отдельные отсчёты. Можно передать два изображения одинаковой формы и типа либо заменить одно значение числом. Для двух целых констант выбирается uint8 или uint16 по диапазону, в остальных случаях float32.
- `clip(src, lo, hi)` ограничивает значения. `normalize(src, lo=0, hi=None)` растягивает общий диапазон до границ типа или до 0…1 для float32. Постоянный вход даёт lo. Для целочисленных входов нужны целые границы, половины при нормализации округляются вверх. Для float32 нормализация требует конечных значений.
- `diff(src, axis=-1)` вычисляет первую разность, сохраняя тип. Для uint8 и uint16 вычитание циклическое. Ось должна содержать хотя бы два элемента.
- `cumsum(src, axis=None)` накапливает сумму в uint64 или float32. `roll(src, shift, axis=None)` сдвигает циклически с сохранением формы. Без оси обход идёт в порядке строк. Допустима одна ось, в том числе отрицательная.
- `bincount(src, minlength=0)` считает вхождения целых значений во всех каналах вместе. Длина вектора uint64 равна большему из minlength и максимума плюс один.
- `interp(src, xp, fp)` возвращает float32. Узлы xp строго возрастают. За границами используются крайние значения fp, входные NaN сохраняются.
- `stack(inputs, axis=0)` добавляет ось, `concatenate(inputs, axis=0)` объединяет по существующей. `copy_contiguous(src)` всегда возвращает независимую копию.

Для входов Image векторы, суммы uint64 и формы, не представимые как изображение, возвращаются в виде типизированного буфера с `.shape`, `.dtype` и `.buffer`. Массивы NumPy возвращаются как ndarray.

### Статистика изображений

Для этой функции нужна сборка с `mars_isp_statistics_v2`. Поддерживаются `Image` и массивы NumPy типов `uint8`, `uint16` и `float32` с системным порядком байтов, формы H×W или H×W×C, от 1 до 4 каналов. Непрерывный выровненный вход используется напрямую. При необходимости обёртка копирует массив NumPy.

```python
import mars_isp as mars

image = mars.imread("photo.png")
stats = image.statistics(percentiles=(1, 50, 99))
print(stats["mean"], stats["std"], stats["percentiles"])

region = (0, 0, min(320, image.width), min(240, image.height))
for channel in mars.statistics(image, roi=region, per_channel=True, histogram=True):
    print(channel["min"], channel["max"], channel["histogram"][0])
```

По умолчанию результат — словарь для всех отсчётов вместе. С `per_channel=True` возвращается кортеж словарей в порядке каналов. Поля `count` и `count_nonzero` целочисленные. Тип `sum`, `min`, `max` зависит от входа. Для `mean`, `var` и `std` используется двойная точность. Дисперсия делится на `count - ddof`, по умолчанию `ddof=0`. Кортеж `percentiles` сохраняет порядок запроса и повторы. Значения от 0 до 100 интерполируются линейно между соседними рангами. Для целочисленных входов при `histogram=True` поле `histogram` содержит независимое от исходника представление памяти с 256 или 65536 счётчиками uint64.

```python
print(image.statistics(fields=("mean", "std", "argmax"), nonfinite="omit"))
print(image.quantile((0.05, 0.95), per_channel=True))
print(mars.percentile(image, 50))
```

Для выбора отдельных показателей задайте `fields`. С `fields=()` можно получить только процентили или гистограмму. Методы `sum`, `mean`, `var`, `std`, `count_nonzero`, `argmin`, `argmax`, `median`, `percentile` (0–100) и `quantile` (0–1) доступны также как функции модуля. При равенстве экстремумов выбирается первое вхождение в порядке строк исходного изображения. Общий индекс равен `(y * width + x) * channels + c`, поканальный — `y * width + x`, даже при заданном ROI.

Для `float32` значения NaN и ±Inf в выборке вызывают ValueError. С `nonfinite="omit"` пропускаются отдельные нечисловые и бесконечные отсчёты. Пустая выборка хотя бы в одном запрошенном канале вызывает ValueError. Сумма вычисляется с компенсацией в float64, дисперсия — вторым проходом. Только для процентилей float32 сохраняется и сортируется копия выбранных значений.

Координаты `roi=(x, y, ширина, высота)` отсчитываются от левого верхнего угла. Маска `mask` типа uint8 или bool имеет размер всего кадра H×W. Учитываются ненулевые пиксели маски внутри ROI. Выход за границы и пустая выборка вызывают ValueError. Для дисперсии и стандартного отклонения требуется `0 <= ddof < count`.

### Объединённые операции и потоковый ISP

```python
import mars_isp as mars

raw = mars.Image(640, 480, dtype="uint16")
corrected = mars.black_gain(raw, black=64, gain=1.2)
mask, hits = mars.threshold_count(corrected, 900)
maps = mars.compose_maps(320, 240, [
    ("crop", 160, 120),
    ("rotate", 1.5, 319.5, 239.5),
], as_image=True)

pipe = mars.IspPipeline(raw_only=True, raw_steps=())
for tensor in pipe.run_stream([corrected], maps=maps,
                              normalize=dict(width=160, height=120, swap_rb=True)):
    print(tensor.shape, tensor.dtype)
```

- `black_gain` принимает uint8/uint16, H×W или H×W×C с 1–4 каналами. Вычисляет `max(src - black, 0) * gain` в float32, округляет половины вверх и ограничивает диапазоном типа. Уровень чёрного задаётся в отсчётах, коэффициент неотрицательный. Оба параметра можно задать по каналам. На Bayer с одним каналом они общие для всех позиций CFA.
- `threshold_count` возвращает бинарное изображение того же типа и число отсчётов строго выше порога, включая каждый канал отдельно. Значение переднего плана по умолчанию равно максимуму типа. При `maxval=0` счётчик сохраняет число прошедших порог отсчётов.
- `resize_normalize(rgb, width, height, swap_rb=False, scale=None, bias=0)` возвращает H×W×3 float32 из uint8/uint16. Билинейная интерполяция по центрам пикселей с повтором границы, затем перестановка R/B и `value * scale + bias` в порядке выходных каналов. По умолчанию масштаб равен 1/255 или 1/65535. Промежуточного округления нет.
- Во всех трёх операциях `out=` должен иметь тот же вид хранения, правильную форму и тип, отдельный непрерывный выровненный буфер с правом записи. Некорректный выход вызывает `ValueError`. При отсутствии `out` результат независимый. Непрерывный вход читается напрямую, для среза ndarray возможна копия. Параллельные вызовы должны использовать разные выходы.

`compose_maps(width, height, steps)` строит две таблицы float32 для `mars.remap(src, *maps)`. Шаги идут от пикселя результата к исходнику. Доступны сдвиг `("crop", x, y)`, поворот вокруг точки `("rotate", градусы, cx, cy, масштаб)` с масштабом 1 по умолчанию, `("matrix", девять_чисел_по_строкам)` с делением на третью координату и `("remap", mx, my)` с билинейной выборкой из карты оптики. Первым шагом может быть `("polar", cx, cy, r0, r1, начало, размах)`, углы по умолчанию 0° и 360°. Выход за пределы промежуточной карты и нулевой знаменатель дают (−1, −1). Для таких точек используйте постоянную границу. Одна интерполяция изображения может дать результат, отличный от последовательных вызовов.

`run_stream` запрашивает по одному Bayer-кадру при каждом продвижении итератора. Пока потребитель не запросил следующий результат, следующий кадр не читается. При использовании `workspace=` или `normalize["out"]` сохраняйте удерживаемые результаты через `copy()`. Владелец камеры должен сохранять буфер действительным до завершения обработки.

Для карт оптики, `preview_tables` и `acquire_stream_plane` можно задать `as_image=True` даже при установленном NumPy. `RawStacker`, `build_defect_map` и `write_dng` принимают одноканальный uint16 Image. Карта дефектов для Image возвращается списком пар (y, x). Передайте `tuple(zip(*pairs)) if pairs else None` в `correct_defect_pixels`. Строку `"8:9,10:11"` разбирает `load_defect_map`. Файлы .npy и проверка паритета с OpenCV требуют соответствующих внешних библиотек. Для интегральной суммы возвращается типизированный буфер uint64 или float64.

### Image без NumPy и Pillow

Нужна сборка из этой ветки. В опубликованных ранее колёсах 0.10.2 этих изменений ещё нет. Базовый пакет работает без сторонних пакетов Python. Для работы с ndarray можно установить `pip install ".[numpy]"`.

```python
import mars_isp as mars

image = mars.imread("photo.png")
small = image.resize(960, 540).normalize().gamma(0.45)
print(small.shape, small.mean())
small.save("result.png")

# В кадре RGGB 10 бит на отсчёт, хранение в uint16 без отступов.
def process(data, width, height):
    raw = mars.Image.from_buffer(data, width, height, dtype="uint16")
    rgb = mars.IspPipeline().run(raw, pattern="RGGB", white_level=1023)
    rgb.save("frame.jpg", quality=90)
```

<a id="p6-formats"></a>

#### Файлы, страницы TIFF и кадры камер

```python
import mars_isp as mars

image = mars.imread("photo.png")
blob = mars.imencode(image, "webp")
restored = mars.imdecode(blob)
print(mars.image_info(blob))
mars.imwrite("series.btf", [image, restored], rows_per_strip=32)
second = mars.imread("series.btf", page=1, max_bytes=128 << 20)
second.save("copy.dat", format="png")
```

| Формат | Поддержка |
|---|---|
| PNG, JPEG | Существующие кодеки. Для PNG можно задать `level`, для JPEG — `quality`, `full_chroma` и `bgr`. |
| TIFF, BigTIFF | Несжатые Gray, RGB, RGBA с 8 или 16 бит на канал. Каналы одного пикселя хранятся подряд. Оба порядка байтов читаются, запись в системном порядке. Расширения `.tif`, `.tiff`, `.btf`, `.tf8`, `.bigtiff`. |
| WebP | Чтение статических изображений. Запись без потерь, 8 бит, Gray, RGB или RGBA. При чтении серый представлен тремя каналами RGB. |
| PGM, PPM | Двоичные P5 и P6. Отсчёты 16 бит хранятся старшим байтом вперёд. При нестандартном максимуме диапазон масштабируется до 255 или 65535. |
| BMP | Чтение несжатых 24- и 32-битных строк в обоих направлениях, четвёртый байт игнорируется. Запись RGB8 в 24-битный BMP. |

`imread` и `imdecode` возвращают самостоятельный `Image`. Для чтения укажите индекс `page` с нуля. Лимит `max_bytes` по умолчанию 512 МиБ относится к декодированным пикселям одной страницы. Рабочие массивы кодека в него не входят. `image_info` принимает путь или байты, возвращает формат, ширину, высоту, число каналов, тип, номер страницы, `has_next` и `decoded_bytes`. Он проверяет заголовок, полная проверка полезных данных выполняется при декодировании. EXIF и ICC автоматически не переносятся.

В `imwrite` и `imencode` передайте `Image` либо массив NumPy, а для нескольких страниц TIFF — список или кортеж. Число строк полосы задаётся в `rows_per_strip` (64 по умолчанию). Для большого TIFF используйте `imwrite`, который пишет полосы во временный файл рядом с назначением и заменяет файл после успешной записи. `imencode` собирает все байты в памяти. При повреждении данных или превышении лимита возникает `ValueError`, при ошибке записи — `OSError`. Наличие TIFF и WebP определяется при сборке Rust. `cargo build --release --no-default-features` отключает оба кодека, `--features tiff` или `--features webp` включает выбранный. Лицензии новых компонентов поставляются в `mars_isp/CODEC_LICENSES.txt`.

```python
# Отдельные плоскости NV12 с отступами
rgb = mars.decode_camera((y_plane, uv_plane), 1920, 1080, "nv12",
                         strides=(2048, 2048), matrix="bt709", as_image=True)
# Один кадр с двумя пикселями RGB565, красный и синий
pair = mars.decode_camera(bytes([0, 248, 31, 0]), 2, 1, "rgb565", as_image=True)
```

Для `nv12` и `nv21` укажите Y и UV либо VU. Для `i420` (псевдоним `yuv420`) укажите Y, U, V, для `yv12` — Y, V, U. Для 4:2:0 обе размерности чётные. Для `yuyv` (псевдоним `yuy2`) и `uyvy` нужна чётная ширина. Шаг каждой строки в байтах задаётся через `strides`. В едином буфере следующая плоскость начинается после всех строк предыдущей, включая отступ последней. В раздельных буферах последний отступ можно опустить. Матрица `bt601` и ограниченный диапазон выбраны по умолчанию. Доступны `matrix="bt709"` и `full_range=True`.

Для `rgb565` и `rgb565le` младший байт первый, для `rgb565be` — старший. Для `mjpeg` передайте один самостоятельный JPEG с заданными шириной и высотой. Разбор видеоконтейнеров отсутствует. Выход — RGB8 или BGR8 при `bgr=True`, с формой H×W×3. Задайте `as_image=True` для `Image`, иначе при наличии NumPy возвращается ndarray.

<a id="raw-packing"></a>

#### Упакованный RAW и подбор экспозиции

```python
import mars_isp as mars

# Пример для двух пикселей 0x123 и 0xABC
raw = mars.unpack_raw(bytes([0x12, 0xAB, 0xC3]), 2, 1, "mipi12", as_image=True)
cfg = mars.Config().set_bit_depth(12)
cfg.configure("recommend_exposure", white_level=cfg.isp.white_level,
              target=0.35, max_clipped=0.01, max_step_ev=0.25)
plan = cfg.call("recommend_exposure", raw, current_us=1000)
print(plan["next_us"], plan["delta_ev"], plan["brightness"], plan["clipped_fraction"])
```

| packing | Пикселей / байтов | Раскладка в строке |
|---|---|---|
| [mipi10](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-srggb10p.html) | 4 / 5 | 4 старших байта и 4 пары младших битов в байте 5 |
| [mipi12](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-srggb12p.html) | 2 / 3 | 2 старших байта и 2 младшие тетрады в байте 3 |
| [mipi14](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-srggb14p.html) | 4 / 7 | 4 старших байта и младшие 6 бит каждого пикселя в трёх следующих байтах |
| raw12le, raw14le | Любая ширина | Непрерывная последовательность 12 или 14 бит на отсчёт младшим битом вперёд |

Для MIPI нужны целые группы, младшие биты первого пикселя начинаются с бита 0. Для LE каждая строка начинается с нового байта, лишние старшие биты последнего байта игнорируются. Это плотная упаковка. Для уже распакованного Mono12 в 16-битном контейнере подходит `Image.from_buffer` с `dtype="uint16"` и системным порядком байтов. Проверьте раскладку по документации камеры.

Вход — непрерывный байтовый буфер. `stride` задаёт шаг строки с отступом в байтах, по умолчанию строки идут вплотную. После последней строки отступ необязателен. Выход — плоскость H×W uint16 без масштабирования. Можно передать отдельный выровненный записываемый плотный `out=` нужной формы. Вложенное представление только для чтения может копироваться. Неверный размер, формат или шаг вызывают `ValueError`. Для параллельных вызовов нужны отдельные выходы.

`recommend_exposure` принимает плоскость uint8 или uint16 и фактическую выдержку в микросекундах. Яркость — среднее по всем отсчётам `roi=(x, y, width, height)`, делённое на `white_level` (по умолчанию 255 или 1023). При отсутствии ROI используется весь кадр. Пересветы считаются по всему изображению при значении от `clip_frac * white_level` включительно. Доли задаются от 0 до 1. При превышении `max_clipped` снижение выдержки имеет приоритет. Шаг ограничен `max_step_ev` (0…16), выдержка — диапазоном `min_us…max_us`, который должен включать текущую. Укажите допустимые пределы вашей камеры. Функция не отправляет команды и не хранит состояние между вызовами.

#### Калибровка Bayer до демозаики

```python
# raw, master_dark и master_flat имеют одинаковую форму и положение пикселей
clean = mars.calibrate_raw(raw, dark=master_dark, flat=master_flat,
                           white_level=4095, pattern="RGGB",
                           max_gain=4.0, equalize_green=True)
rgb = mars.Config().set_bit_depth(12).run(clean)
```

Передайте хотя бы один эталон. Подходят uint8, uint16 и float32 в единицах сенсора, включая результат `RawStacker.result()`. Выбирайте эталоны для соответствующих настроек сенсора. Функция вычитает один и тот же dark из RAW и исходного flat. Для уже скорректированного flat применяйте операции отдельно. Поправка равна среднему полезному сигналу соответствующей фазы, делённому на полезный сигнал пикселя, с ограничением `max_gain` сверху. При `equalize_green=True` целевое значение обеих зелёных фаз равно среднему их двух средних.

Пиксели flat с неположительным полезным сигналом или значением от `white_level` исключаются из расчёта и получают только коррекцию dark. При отсутствии пригодных значений в любой фазе возникает `ValueError`. Задайте реальный уровень насыщения сенсора. Для калибровки по умолчанию используется максимум типа. Результат ограничивается диапазоном от нуля до уровня насыщения, округляется до ближайшего целого с половиной вверх и сохраняет тип RAW (uint8 или uint16). Отдельный `out` должен совпадать по типу и форме, быть плотным, выровненным и доступным для записи. Не применяйте повторно ту же поправку через black level или LSC.

<a id="sensor-p5"></a>

#### Температура сенсора, цветовая мишень и серия экспозиций

```python
# dark_10 и dark_35 сняты при одинаковой выдержке и усилении.
dark = mars.temperature_profile([(10, dark_10), (35, dark_35)], temperature=22)
filtered = mars.temporal_raw([raw1, raw2, raw3], threshold=12)
clean = mars.calibrate_raw(filtered, dark=dark, white_level=4095)
cfg = mars.Config().set_bit_depth(12)
cfg.isp.ccm = mars.fit_ccm(measured_patches, target_patches)
cfg.configure("correct_chromatic", red=(0.3, 0, 1.001), blue=(-0.2, 0, 0.999))
rgb = cfg.run(clean, linear_hook=lambda image: cfg.call("correct_chromatic", image))
```

- `temperature_profile` принимает пары «температура сенсора в °C, эталон H×W». Для двух соседних температур Rust линейно интерполирует каждый отсчёт. За пределами таблицы выбирается ближайший край. Температуры должны быть различны. Выход float32. Для dark и flat используйте отдельные таблицы.
- `temporal_raw` принимает от двух совмещённых RAW одной выдержки и фазы Bayer (uint8 или uint16). Для каждого пикселя усредняются отсчёты, отличающиеся от опорного не более чем на `threshold` единиц сенсора. Опорный кадр по умолчанию последний. Половины округляются вверх. Результат того же типа. Порог отсекает заметные изменения, но не компенсирует сдвиг камеры.
- `fit_ccm` принимает два ряда соответствующих троек **линейного** RGB в одинаковом масштабе после баланса белого. Нужны хотя бы три линейно независимых цвета. Для каждой выходной компоненты решается задача наименьших квадратов методом QR без свободного члена. Полученный кортеж из девяти чисел по строкам подходит для `cfg.isp.ccm` и `apply_linear_rgb`. Плашки нужно измерить заранее.
- `correct_chromatic` принимает RGB uint8, uint16 или float32. Для красного и синего задайте `(dx, dy, scale)`. Координаты чтения равны `center + (pixel - center) * scale + (dx, dy)`. Смещения указаны в пикселях. По умолчанию центр находится в середине кадра, смещения нулевые, масштаб 1. Билинейная интерполяция повторяет крайние пиксели. Зелёный канал и тип сохраняются.

```python
# Три совмещённых линейных кадра RGB с одинаковым усилением.
frames = [short_rgb, middle_rgb, long_rgb]
times = [500, 2000, 8000]  # мкс
hdr = mars.merge_hdr(frames, times, reference=1, white_level=4095, motion=0.08)
mapped = mars.local_tone_map(hdr, sigma=3, shadows=0.5, shoulder=1.0)
fused = mars.exposure_fusion(frames, times, reference=1, white_level=4095)
```

- Для `merge_hdr` и `exposure_fusion` нужны минимум два совмещённых линейных кадра H×W или H×W×3 с положительными выдержками в одинаковых единицах. Отношение опорной выдержки к каждой другой должно лежать в диапазоне 1e−12…1e12. По умолчанию индекс опорного кадра равен `len(frames) // 2`. Укажите уровень насыщения сенсора, по умолчанию он равен 255, 65535 или 1 для uint8, uint16 и float32. Отрицательные и нечисловые значения недопустимы.
- Оба режима сравнивают пиксели в масштабе более длинной выдержки с учётом насыщения. Разница хотя бы по одному каналу выше `motion` (0…1) исключает пиксель из смешивания. Вес равен `p * (1 - p)`, где p — наибольшая нормированная компонента пикселя. При нулевой сумме весов используется опорный пиксель. `merge_hdr` пересчитывает яркость к опорной выдержке и возвращает float32, включая значения выше 1. `exposure_fusion` смешивает отсчёты без пересчёта яркости и возвращает float32 в диапазоне 0…1. Детали восстанавливаются только при наличии полезного сигнала хотя бы на одном кадре.
- `local_tone_map` принимает неотрицательный линейный RGB float32 с уровнем белого 1. Размытая яркость с зеркальными границами задаёт локальное усиление теней. `sigma` от 0,05 до 128 пикселей. `shadows` и `shoulder` от 0 до 16 регулируют подъём теней и сжатие светов. На пиксель применяется единый множитель для трёх каналов. Результат — линейный RGB float32 в диапазоне 0…1 без кодирования sRGB.
- Функции работают с `Image` и NumPy. Для каждого вызова типы и размеры кадров серии должны совпадать. Неконтинуальные входы NumPy приводятся к плотному виду. Все операции с изображениями принимают отдельный плотный выровненный записываемый `out` соответствующей формы и типа. Используйте отдельные выходы и настройки для параллельных вызовов. Ошибочные размеры, несовместимые диапазоны и вырожденная мишень вызывают `ValueError`.

Для заимствования памяти нужен выровненный буфер с доступом на запись, плотными строками и системным порядком байтов. Сохраняйте доступ к буферу камеры до конца обработки. Для независимой копии используйте `copy=True`. Для упакованного Mars Mono10 используйте `mars.unpack_mono10(data, width, height, as_image=True)`.

Через `image.buffer` доступен типизированный memoryview. При установленном NumPy вызов `np.asarray(image)` разделяет память с изображением. При повторном использовании `IspWorkspace` результат может перезаписаться на следующем кадре. Сохранить его можно через `image.copy()`.

Без NumPy доступны PNG и JPEG, стандартный ISP, базовая геометрия, статистика, ряд фильтров и сшивка с фиксированным шагом. Некоторые дополнительные функции, включая расчёт оптических карт, RawStacker и сшивку половин панорамы, пока требуют NumPy. Для сравнения двух путей запустите `python -m tests.bench_image raw_photo1_c1.png stitched_orig_c1.png` из корня проекта с NumPy.

Быстрая нативная библиотека обработки RAW/RGB-изображений (ISP) и захвата с USB3 Vision / GenICam камер на **Rust** с **AVX2 (`x86_64`)**, **NEON (`aarch64`)** и многопоточностью, подключаемая к **Python (NumPy)** через `ctypes` без лишних копирований.

### Основные возможности

- **Быстрая демозаика Bayer → RGB (`uint8` / `uint16`, RGGB / BGGR / GRBG / GBRG)**:
  - **Edge-Aware 3×3** (`method="ea"`) — для live-стрима и превью (AVX2 + NEON + многопоточность)
  - **Malvar-He-Cutler 5×5** (`method="malvar5x5"`) — качественная линейная демозаика (AVX2 + NEON + многопоточность)
  - **RCD** (`method="rcd"`) — Ratio-Corrected Demosaicing для мелких деталей (AVX2 + NEON + многопоточность)
  - **AHD** (`method="ahd"`) — Adaptive Homogeneity-Directed (AVX2 + NEON + многопоточность)
- **Фильтры для RAW и RGB**:
  - **Удаление горячих и битых пикселей** (`hotpix_cfa`, `correct_defect_pixels`, `build_defect_map`) — 8-соседняя медиана + MAD-порог и карты дефектов с переиспользованием буфера `out=`
  - **Шумоподавление в сыром Bayer** (`denoise_bayer`) — стабилизация дисперсии Анскомба + 5×5 билатеральный фильтр
  - **Оценка и вычитание уровня чёрного** (`estimate_cfa_black`, `black_level`) — по внешнему кольцу или всему кадру (`rim_frac <= 0`) поканально для CFA
  - **2D-выравнивание виньетирования и радиальный шейдинг** (`lsc_mesh`, `radial_shade`, `mask_ring`)
  - **Повышение резкости яркости + анти-спайк** (`sharpen_y`)
  - **Финишная цветокоррекция RGB в один проход** (`finish_still_rgb`, `apply_preview`, `bayer8_stream_color`, `srgb_lut`) — баланс белого, CCM 3×3, радиальный шейдинг, lift/gamma/shoulder/sRGB LUT
  - **Настраиваемые AWB, подавление каймы и цветового шума** (`auto_wb_lift`, `neutralize_clipped`, `defringe`, `denoise_chroma`) — все пороги настраиваются через C-ABI структуры и параметры Python
  - **Декларативный конвейер и пресеты** (`IspPipeline.standard()`, `IspPipeline.fisheye()`, `IspWorkspace`, `apply_step`)
  - **Распаковка 10-битного Bayer и 2×2 даунсэмплинг** (`unpack_mono10`, `bayer_cells`)
- **Геометрия, оптика, сшивка и фильтры**:
  - `remap`, `resize` (точный дробный Q12 `INTER_AREA` и `bilinear`, 1/3/4 канала), `rotate` (1/3/4 канала), `polar_unwrap`, `align_sad`, `blend_feather`
  - **Сшивка керна и полос** (`mars_isp.stitch`): `stitch_fixed`, `stitch_sad`, `stitch_placed`, `stitch_vertical_seam` (параллельный DP-шов), `stitch_halves`, `stitch_halves_with_report`, `align_halves`, `estimate_halves_tilt`
  - **Построители карт fisheye и развёртки 360°** (`build_fisheye_undistort_maps`, `build_borehole_unwrap_maps`, `build_borehole_wall_maps`)
  - `gaussian_blur`, `sobel`, `erode`, `dilate`, `richardson_lucy`, `noise_sigma`, `temporal_denoise_bgra`
- **Стекинг RAW, DNG, кодирование и стриминг**:
  - `RawStacker` (trimmed-mean), `write_dng` (скалярный или 2×2 CFA `black_level`, `color_matrix`, `as_shot_neutral`, `camera_make`, `illuminant`, `orientation`)
  - Кроссплатформенное параллельное кодирование JPEG/PNG на Rust (`encode_jpeg`, `save_jpeg`, `encode_png`, `save_png`, `encode_png16_gray`, `compress_strip_bgr`) с поддержкой `Gray8`/`RGB8`/`RGBA8`/`RGB16`/`RGBA16`, адаптивным фильтром PNG (`level >= 6`), потоковой записью `IDAT` и метаданными `pHYs`/JFIF DPI
  - `PlanePool` (переиспользование `uint8`/`uint16` 2D/3D буферов) и `LatestFramePipeline`
- **Захват USB3 Vision / GenICam и управление рантаймом**:
  - Linux `libaravis-0.8` (`AravisBackend`, `AravisCamera`, `NativeBayerStream`) с форматами 8/10/12-bit Bayer и `Mono8`/`Mono10`/`Mono12`, а также `reverse_x`/`reverse_y`
  - Windows GenTL / Harvesters (`GentlAravis`, `discover_cti_files`, `register_cti_dirs`)
  - Многоразовый `WorkerPool` без пересоздания потоков на вызов, управление потоками (`set_num_threads`, `get_num_threads`, `MARS_ISP_THREADS`), диагностика (`info()`, `simd_caps()`, `__version__`), строгий режим `strict=True` и PEP 561 типизация (`py.typed`)

---

### Сравнение производительности (20 Мп, `5472×3648` `uint16`)

#### 1. ПК (`Windows x86_64`, AVX2 + многопоточность) против OpenCV и скалярной версии

| Задача | Было (OpenCV / скалярный код) | Стало в `mars-isp` (AVX2) | Ускорение |
| :--- | :--- | :--- | :--- |
| **Удаление горячих пикселей в RAW** (`uint16`) | 107.2 мс *(OpenCV `medianBlur` + NumPy)* | **19.0 мс** | **в 5.6× быстрее** |
| **Удаление горячих пикселей в RAW** (`uint8`) | 95.4 мс *(OpenCV `medianBlur` + NumPy)* | **13.7 мс** | **в 7.0× быстрее** |
| **Шумоподавление в RAW (Anscombe 5×5)** | 1005.8 мс *(OpenCV `fastNlMeansDenoising`)* / 2842.2 мс *(скаляр)* | **80.8 мс** | **в 12.4× vs OpenCV** *(35.2× vs скаляр)* |
| **Выравнивание виньетирования по 2D-сетке** | 347.7 мс *(1 поток)* | **14.5 мс** | **в 24.0× быстрее** |
| **Резкость яркости + анти-спайк** | 262.3 мс *(скаляр)* | **57.1 мс** | **в 4.6× быстрее** |
| **Демозаика AHD** | 378.8 мс *(скаляр)* | **137.3 мс** | **в 2.8× быстрее** |
| **Демозаика Malvar 5×5** | 9.6 мс *(скаляр)* | **6.1 мс** | **в 1.57× быстрее** |
| **Демозаика Edge-Aware 3×3** | — | **4.5 мс** | — |
| **Демозаика RCD** | 49.5 мс *(скаляр)* | **49.1 мс** | ~1.0× |

#### 2. Raspberry Pi (`aarch64`, 4 ядра, ARM64 NEON + многопоточность)

| Задача | Было на Pi (без NEON) | Стало на Pi (NEON) | Ускорение |
| :--- | :--- | :--- | :--- |
| **Выравнивание виньетирования по 2D-сетке** | 436.9 мс | **50.2 мс** | **в 8.7× быстрее** |
| **Удаление горячих пикселей в RAW** (`uint16`) | 442.2 мс | **71.4 мс** | **в 6.2× быстрее** |
| **Резкость яркости + анти-спайк** | 622.9 мс | **110.3 мс** | **в 5.6× быстрее** |
| **Шумоподавление в RAW (Anscombe 5×5)** | 1225.1 мс | **298.3 мс** | **в 4.1× быстрее** |
| **Демозаика Malvar 5×5** | 40.7 мс | **25.1 мс** | **в 1.62× быстрее** |
| **Демозаика AHD** | 1543.7 мс | **1040.2 мс** | **в 1.48× быстрее** |
| **Демозаика RCD** | 262.3 мс | **249.8 мс** | **1.05×** |
| **Демозаика Edge-Aware 3×3** | 27.0 мс | **25.7 мс** | ~1.0× *(NEON уже был)* |

#### 3. Замеры конвейера, zero-alloc `uint16`, геометрии и 4K-кодирования (`v0.10.2`, `tests/bench_mars_isp.py`)

Кадр `5472×3648` (`19.96 Мп`) и `3840×2160` (`4K`), ABI v4 (`python tests/bench_mars_isp.py`):

| Операция | ПК (`x86_64` AVX2) | Мини-ПК (`x86_64` AVX2) | RPi (`aarch64` NEON) | Примечание |
| :--- | ---: | ---: | ---: | :--- |
| **`black_level` (`20 Мп u16`)** | **1.90 мс** | **5.64 мс** | **13.07 мс** | Нативный AVX2 / NEON + WorkerPool |
| **`auto_wb_lift` (`20 Мп u16`)** | **0.71 мс** | **1.57 мс** | **2.49 мс** | Прямой путь по `u16` без `f32` |
| **`finish_still_rgb` (`20 Мп u16→u8`)** | **10.39 мс** | **22.80 мс** | **40.04 мс** | Fused WB + CCM + LUT |
| **`IspPipeline.run` (`20 Мп шум + ws`)** | **67.34 мс** | **164.11 мс** | **313.26 мс** | Полный zero-alloc конвейер Bayer→sRGB |
| **`IspPipeline.run` (`20 Мп реалист. + ws`)** | **45.41 мс** | **106.54 мс** | **215.56 мс** | Градиенты + края + 0.1% горячих пикс. |
| **`dpc` (`20 Мп u16`, 0.1% горячих)** | **4.27 мс** | **7.72 мс** | **14.43 мс** | Целочисленный `u16` SIMD + `median9_u16` |
| **`frame_stats` (`20 Мп u16`)** | **1.80 мс** | **6.33 мс** | **7.49 мс** | Однопроходная статистика кадра |
| **`remap` (`20 Мп u8`, fast Q8)** | **30.73 мс** | **79.60 мс** | **93.13 мс** | Билинейный warp Q8 |
| **`polar_unwrap` (`4096×1400 u8`, Q8)** | **15.56 мс** | **33.39 мс** | **141.38 мс** | Скважинная развёртка fisheye 360° |
| **`resize` (`20 Мп → 1080p u8`, Q12 `area`)** | **6.25 мс** | **21.06 мс** | **23.28 мс** | Точный дробный Q12 `INTER_AREA` |
| **`encode_png` (`4K реалист.`, `lvl=1` / `lvl=9`)** | **12.28 / 17.14 мс** | **20.16 / 70.72 мс** | **37.66 / 57.88 мс** | Адаптивный AVX2 `lvl=9` сжимает `2.42 МБ → 0.04 МБ` |
| **`encode_png` (`4K шум`, `lvl=1` / `lvl=9`)** | **31.24 / 30.31 мс** | **107.29 / 212.03 мс** | **151.20 / 252.62 мс** | Multi-IDAT + stored-блоки для несжимаемого шума |
| **`encode_png` (`12.3 Мп реальный кадр`, `lvl=9`)** | **326.71 мс** | — | — | `zlib-rs` tune (`max_chain=256`); **21.6× быстрее** Pillow (`7066.5 мс`) |
| **`compress_strip_bgr` (`4K шум`, `lvl=1`)** | **15.48 мс** | — | — | Fused AVX2 BGR→RGB Sub + параллельный deflate |
| **`encode_jpeg` (`4K шум`, `q=85`)** | **19.86 мс** | **50.08 мс** | **59.42 мс** | 2D AVX2 AAN DCT + SWAR BitWriter + DRI/RST |

#### 4. Замена операций Pillow и NumPy (ПК `Windows x86_64` AVX2 + `WorkerPool`, 4K / 20 Мп `5472×3648`)

| Операция | Pillow / NumPy | `mars_isp` (Rust + MT) | Ускорение |
| :--- | ---: | ---: | ---: |
| **`rot90` 90° / 180° / 270° (`20 Мп RGB u8`, `out=`)** | 124.5 / 91.1 / 115.1 мс *(NumPy `ascontiguousarray`)* | **18.7 / 11.1 / 17.2 мс** | **6.7× / 8.2× / 6.7×** |
| **`decode_jpeg` (`4K RGB`)** | 77.9 мс *(Pillow)* | **45.8 мс** | **1.7×** *(без PIL)* |
| **`decode_png` (`4K RGB`)** | 98.48 мс *(Pillow)* | **55.11 мс** | **1.79×** *(без PIL, AVX2 unfilter)* |
| **`convert` `rgb_to_bgr` (`20 Мп RGB u8`, `out=`)** | 98.9 мс *(NumPy)* | **6.16 мс** | **16.0×** |
| **`convert` `rgba_to_rgb` (`20 Мп RGBA u8`, `out=`)** | 127.3 мс *(NumPy)* | **6.90 мс** | **18.5×** |
| **`convert` `rgb_to_gray` (`20 Мп RGB u8`, `out=`)** | 311.2 мс *(NumPy)* | **14.69 мс** | **21.2×** |
| **`flip` H+V (`20 Мп RGB u8`, `out=`)** | 132.2 мс *(NumPy)* | **15.43 мс** | **8.6×** |
| **`transpose` (`20 Мп RGB u8`, `out=`)** | 186.1 мс *(NumPy)* | **24.35 мс** | **7.6×** |
| **`crop` (`3000×2000 RGB u8`, `out=`)** | 4.71 мс *(NumPy)* | **1.31 мс** | **3.6×** |
| **`pad` `reflect` 16px (`20 Мп RGB u8`, `out=`)** | 17.83 мс *(NumPy)* | **6.23 мс** | **2.9×** |
| **`invert` (`20 Мп RGB u8`, `out=`)** | 50.06 мс *(NumPy)* | **5.77 мс** | **8.7×** |
| **`autocontrast` (`20 Мп RGB u8`, `out=`)** | 150.7 мс *(Pillow `ImageOps`)* | **68.45 мс** | **2.2×** |
| **`equalize` (`20 Мп RGB u8`, `out=`)** | 133.7 мс *(Pillow `ImageOps`)* | **49.60 мс** | **2.7×** |
| **`absdiff` (`20 Мп RGB u8`, `out=`)** | 230.3 мс *(NumPy)* | **8.29 мс** | **27.8×** |
| **`add_weighted` (`20 Мп RGB u8`, `out=`)** | 986.6 мс *(NumPy)* | **37.56 мс** | **26.3×** |
| **`scale_clamp` `f32→u8` (`20 Мп`, `out=`)** | 120.7 мс *(NumPy)* | **18.60 мс** | **6.5×** |
| **`apply_lut` `u8` (`20 Мп RGB`, `out=`)** | 298.6 мс *(NumPy)* | **9.31 мс** | **32.1×** |
| **`median_mad` `f32` (`20 Мп`)** | 827.1 мс *(NumPy)* | **181.96 мс** | **4.5×** |
| **`split_channels` (`20 Мп RGB u8`)** | 44.07 мс *(NumPy)* | **13.16 мс** | **3.3×** |
| **`merge_channels` (`20 Мп RGB u8`, `out=`)** | 69.39 мс *(NumPy)* | **6.96 мс** | **10.0×** |
| **`minmax` `f32` (`20 Мп`)** | 13.51 мс *(NumPy)* | **2.96 мс** | **4.6×** |
| **`histogram` `u8` (`20 Мп RGB`)** | 303.91 мс *(NumPy `bincount`)* | **5.85 мс** | **52.0×** |
| **`median_blur` `k=3` (`20 Мп Gray u8`)** | 1903.91 мс *(Pillow)* | **2.97 мс** | **~641×** |
| **`gaussian_blur` `σ=1.5` (`20 Мп Gray u8`)** | 395.53 мс *(Pillow)* | **18.68 мс** | **21.2×** |
| **`erode` / `dilate` `k=3` (`20 Мп Gray u8`)** | — | **2.20 / 2.25 мс** | AVX2 3×3 min/max |
| **`resize` `20 Мп → 1080p` (`RGB u8`)** | 124.63 мс *(Pillow)* | **13.87 мс** | **9.0×** |

#### 5. Классическое CV: `mars_isp` против OpenCV `cv2` (ПК `Windows x86_64` AVX2, `20 Мп` / `1080p`)

| Операция | `mars_isp` (Rust + AVX2) | `cv2` (OpenCV) | `NumPy` | Ускорение vs `cv2` |
| :--- | ---: | ---: | ---: | ---: |
| **`clahe` (`20 Мп Gray u8`, `8×8`)** | **17.63 мс** | 18.58 мс | — | **1.05×** |
| **`median_blur` (`20 Мп Gray u8`, `k=3`)** | **2.97 мс** | 7.67 мс | — | **2.58×** |
| **`threshold` (`20 Мп Gray u8`, Otsu)** | **4.90 мс** | 11.24 мс | — | **2.29×** |
| **`in_range` (`20 Мп RGB u8`)** | **22.06 мс** | 24.12 мс | 626.67 мс | **1.09×** *(28.4× vs NumPy)* |
| **`copy_masked` (`20 Мп RGB u8`)** | **7.51 мс** | 8.90 мс | — | **1.19×** |
| **`laplacian` (`20 Мп Gray u8`)** | **10.67 мс** | 11.21 мс | — | **1.05×** |
| **`filter2d` (`20 Мп Gray u8`, `3×3`)** | **4.76 мс** | 9.14 мс | — | **1.92×** |
| **`integral` (`20 Мп Gray u8`, выход `u64`)** | **21.26 мс** | 23.53 мс | 467.50 мс | **1.11×** *(22.0× vs NumPy)* |
| **`match_template` (`1080p` vs `128×128`)** | **37.35 мс** | 51.18 мс | — | **1.37×** |

---

### Полный справочник функций `mars_isp`

#### 1. RAW и демозаика Bayer
- `unpack_mono10(data, width, height, padding=0)` — четыре старших байта и один байт с младшими парами битов. Для других схем см. [таблицу форматов](#raw-packing).
- `estimate_cfa_black(raw, pattern, white_level, ...)` — поканальная оценка уровня чёрного по внешнему кольцу или всему кадру.
- `black_level(raw, black_pct, white_level=1023.0)` — вычитание уровня чёрного (`uint8`/`uint16`).
- `hotpix_cfa(raw, sigma=6.0)` — удаление одиночных горячих пикселей на сыром Bayer-кадре.
- `correct_defect_pixels(raw, white_level, ..., out=None)` — коррекция горячих/битых пикселей (`u16→f32` и `u16→u16`) с поддержкой статических карт дефектов.
- `build_defect_map(dark_plane, white_level=1023.0, ...)` / `load_defect_map(path)` — построение/загрузка карты битых пикселей `(N, 2)` по темновому кадру.
- `denoise_bayer(raw, strength=1.0, white_level=1023.0)` — шумоподавление в сыром Bayer (преобразование Анскомба + 5×5 билатеральный фильтр).
- `demosaic(raw, pattern, *, out=None, method="ea")` — демозаика Bayer → RGB (`"ea"`, `"malvar5x5"`, `"rcd"`, `"ahd"`; `uint8`/`uint16`).
- `bayer_cells(raw, pattern, cell_step=1, *, out=None)` — быстрый даунсэмплинг 2×2 ячеек Bayer в превью RGB.
- `lsc_mesh(buf, mesh)` — 2D-коррекция виньетирования по билинейной сетке усиления (Bayer 4ch / RGB 3ch).
- `frame_stats(buf, white_level=1023.0, ...)` — однопроходный расчёт статистики кадра (`mean`, `min`, `max`, `clipped_pct`, `p99`).

#### 2. Цвет, тональная коррекция и гистограмма
- `auto_wb_lift(rgb, matrix, white_level, ...)` — автобаланс белого и подъём яркости тёмных кадров (`float32`/`uint16`).
- `neutralize_clipped(rgb, white_level, gains, green_frac=0.98)` — нейтрализация пересвеченных (клипнутых) пикселей.
- `finish_still_rgb(rgb, gains, matrix, ...)` — единый fused-проход: WB, CCM 3×3, радиальный шейдинг, lift/gamma/shoulder и sRGB LUT (`float32`/`uint16 → uint8/uint16`).
- `srgb_lut(gamma=2.2, shoulder=0.0, bits=8)` / `preview_tables(...)` / `apply_preview(...)` / `try_apply(...)` / `bayer8_stream_color(...)` — построение и быстрое потоковое применение LUT и CCM.
- `sharpen_y(rgb, amount=0.5, spike_thresh=0.1)` — подавление спайков + повышение резкости по яркости.
- `defringe(rgb, strength=0.6, ..., out=None)` — подавление фиолетовой/цветной каймы на контрастных границах.
- `denoise_chroma(rgb, strength=4, ..., out=None)` — подавление цветового шума с сохранением яркости.
- `radial_shade(rgb, ...)` / `mask_ring(rgb, ...)` — радиальный шейдинг и мягкая/жёсткая круговая маска (для fisheye).
- `convert(src, mode, *, out=None, strict=False)` — конвертация форматов (`"rgb_to_bgr"`, `"bgr_to_rgb"`, `"swap_rb"`, `"rgba_to_rgb"`, `"rgb_to_rgba"`, `"rgb_to_gray"`, `"gray_to_rgb"`, `"u16_to_u8"`, `"u8_to_u16"`).
- `invert(src, *, out=None, strict=False)` — побитовая инверсия (`max_val - x`) для `uint8`/`uint16`.
- `autocontrast(src, cutoff=0.0, *, out=None, strict=False)` — поканальное растяжение контраста по квантилям гистограммы (альфа сохраняется).
- `equalize(src, *, out=None, strict=False)` — поканальная эквализация гистограммы (альфа сохраняется).
- `flip_rgb(frame, *, hflip=False, vflip=False, out=None)` — быстрое отражение `RGB8`/`RGB16`.

#### 3. Кодеки (PNG, JPEG, DNG)
- `encode_jpeg(frame, quality=70, *, bgr=False, full_chroma=False, dpi=None, strict=False)` / `save_jpeg(path, frame, ...)` — параллельный JPEG-кодировщик.
- `decode_jpeg(data, *, strict=False)` — декодирование JPEG (`baseline`/`progressive`, `RGB8`/`Gray8`) в `np.ndarray` без Pillow.
- `encode_png(frame, level=1, *, dpi=None, px_per_meter=None, strict=False)` / `save_png(path, frame, ...)` / `encode_png16_gray(raw, level=3)` / `compress_strip_bgr(bgr, adler_in=1, level=1)` — параллельный PNG-кодировщик и потоковый компрессор полос.
- `decode_png(data, *, strict=False)` — декодирование PNG (`8/16-бит`, `Gray`/`RGB`/`RGBA`/`GA`/Palette) в `np.ndarray` без Pillow.
- `write_dng(path, plane, kind="rggb", ...)` — запись 16-битного Bayer DNG с метаданными.

#### 4. Параллельные операции над массивами (замена NumPy)
- `absdiff(a, b, *, out=None, strict=False)` — попиксельный модуль разности `|a - b|` (`uint8`/`uint16`/`float32`).
- `add_weighted(a, alpha, b, beta, gamma=0.0, *, out=None, strict=False)` — взвешенное смешение `a*alpha + b*beta + gamma`.
- `scale_clamp(src, gain=1.0, bias=0.0, lo=0.0, hi=255.0, *, dtype=None, out=None, strict=False)` — fused `clamp(src * gain + bias, lo, hi)` с опциональной сменой dtype.
- `apply_lut(src, lut, *, out=None, strict=False)` — применение 1D LUT (`256` или `65536` значений) в один проход.
- `median_mad(src, *, strict=False)` — быстрый расчёт `(median, MAD)` для `float32` через `select_nth_unstable`.
- `split_channels(src, *, strict=False)` / `merge_channels(planes, *, out=None, strict=False)` — разбиение `(H, W, 3|4)` на отдельные плоскости и сборка обратно.
- `minmax(src, *, strict=False)` — глобальный `(min, max)` для `uint8`/`uint16`/`float32`.
- `histogram(src, *, strict=False)` — параллельная гистограмма `uint32` (256 бинов для `uint8`, 65536 для `uint16`).

#### 5. Геометрия и оптика
- `rot90(src, k=1, *, out=None, strict=False)` — ортогональный поворот на `0° / 90° / 180° / 270°` (`1/3/4` канала, `uint8`/`uint16`/`float32`).
- `flip(src, *, hflip=False, vflip=False, out=None, strict=False)` — отражение по горизонтали/вертикали (`1/3/4` канала, `uint8`/`uint16`/`float32`).
- `transpose(src, *, transverse=False, out=None, strict=False)` — диагональное (`transpose`) и антидиагональное (`transverse`) отражение.
- `crop(src, x0, y0, width, height, *, out=None, strict=False)` — быстрая вырезка области в C-contiguous буфер.
- `pad(src, padding, *, mode="constant", value=0.0, out=None, strict=False)` — добавление полей (`constant`, `reflect`, `edge`).
- `resize(src, width, height, *, interpolation="bilinear", out=None, strict=False)` — изменение размера (`area` Q12 / `bilinear`, `1/3/4` канала).
- `rotate(src, angle_deg, ..., out=None, strict=False)` — поворот на произвольный угол с билинейной интерполяцией.
- `remap(src, map_x, map_y, *, interpolation="bilinear", border_mode="constant", ...)` — ремаппинг по 2D-картам координат.
- `polar_unwrap(src, ...)` — полярная развёртка круговой области.
- `align_sad(a, b, ...)` / `blend_feather(left, right, ...)` — быстрое выравнивание полос и плавное смешивание.
- `rho_per_focal`, `theta_from_rho_per_focal`, `build_fisheye_undistort_maps`, `build_borehole_unwrap_maps`, `build_borehole_wall_maps` — расчёт оптических моделей и карт развёртки 360°.

#### 6. Пространственные и временные фильтры
- `gaussian_blur(src, sigma, *, out=None)` — сепарабельный 1D+1D фильтр Гаусса (`1/3` канала, `u8`/`u16`/`f32`).
- `sobel(src, *, out_gx=None, out_gy=None)` — градиенты Собеля 3×3 (`gx`, `gy` в `float32`).
- `erode(src, ksize=3, *, out=None)` / `dilate(src, ksize=3, *, out=None)` — быстрая боксовая морфология.
- `richardson_lucy(src, sigma, iterations, *, out=None)` — деконволюция Ричардсона–Люси (`float32`).
- `noise_sigma(src)` — быстрая оценка уровня шума (Immerkaer 3×3).
- `temporal_denoise_bgra(cur, prev, *, alpha=..., motion_threshold=..., out=None)` — временное шумоподавление для BGRA-потока.

#### 7. Сшивка полос и панорам (`mars_isp.stitch`)
`stitch_stream` принимает итератор пар из абсолютной координаты в пикселях и кадра `Image` или массива uint8. Для четырёх кадров шириной 640 с шагом 480 можно записать панораму так.

```python
import mars_isp as mars

stats = mars.stitch.stitch_stream(
    ((480 * i, frame) for i, frame in enumerate(frames)),
    "strip.png", length=2080, reorder=2, late="error",
    curve="multiband", blend_width=8, low_band_width=32,
    gain_match=True, gain_mode="rgb", gain_clamp=(0.75, 1.35),
)
```

Длина `length` задаёт ширину, при `axis="vertical"` — высоту. Размер и число каналов одинаковы во всей серии. Координаты после сортировки начинаются с нуля, растут без разрывов покрытия и заканчиваются полным покрытием заданной длины. Очередь смотрит вперёд на `reorder` кадров (по умолчанию 0). При повторе координаты или движении назад `late="error"` прерывает запись, `"drop"` пропускает кадр. Отрицательные координаты недопустимы. Обновляется только перекрытие, пиксели до начала нового кадра уже зафиксированы. В конце временный файл заменяет целевой. PNG использует промежуточный RAW на диске. RAW содержит строки без заголовка. Отчёт возвращает `width`, `height`, `channels`, `frames`, `dropped`.

Режим `multiband` разделяет сигнал поперёк шва на три полосы. `blend_width` задаёт ширину перехода для деталей, `low_band_width` — радиус сглаживания для нижней полосы. Ошибки регистрации могут оставить двойной контур. Через `cfg = mars.Config()` доступны `cfg.stitch.curve`, `cfg.configure("stitch.stitch_stream", reorder=2, late="drop")` и `cfg.stitch_stream(frames_with_positions, "strip.raw", length=2080)`.

- `stitch_fixed`, `stitch_fixed_to_png`, `stitch_fixed_to_raw` — сшивка с фиксированным смещением (в память или напрямую в PNG/RAW без удержания всего холста).
- `align_sad`, `stitch_sad`, `stitch_sad_with_report`, `stitch_placed` — авто-выравнивание (`sad`/`zmsad`/`zncc`) и сшивка с отчётом и компенсацией яркости/цвета.
- `equalize_seam_ramp`, `align_vertical_sectors`, `align_horizontal_sectors`, `stitch_vertical_seam` — секторное выравнивание, выравнивание рампы яркости и параллельный DP-шов минимальной ошибки.
- `flip_180`, `align_halves`, `estimate_halves_tilt`, `stitch_halves`, `stitch_halves_with_report` — сшивка двух половин керна с авто-поворотом и оценкой микронаклона.

#### 8. Конвейер, стекинг, стриминг и камеры
- `IspPipeline` (`IspPipeline.standard()`, `IspPipeline.fisheye()`), `IspWorkspace`, `apply_step`, `available_steps`, `RAW_STEPS`, `POST_STEPS`, `DEMOSAIC_METHODS` — декларативный zero-alloc ISP-конвейер.
- `RawStacker` — накопление/стекинг RAW-кадров (trimmed-mean).
- `PlanePool`, `LatestFramePipeline`, `acquire_stream_plane`, `copy_stream_plane`, `release_stream_plane`, `parse_stream_roi`, `flip_roi_norm`, `crop_roi`, `crop_roi_with_norm`, `embed_jpeg_roi_tag`, `extract_jpeg_roi_tag` — пул буферов, потоковый пайплайн последнего кадра и работа с ROI-тегами в JPEG.
- `AravisBackend`, `AravisCamera`, `AravisStream`, `AravisFrame`, `AravisError`, `NativeBayerStream`, `discover` — захват камер на Linux через `libaravis-0.8`.
- `GentlAravis`, `GentlCamera`, `GentlStream`, `GentlBuffer`, `discover_cti_files`, `prefer_usb_cti`, `register_cti_dirs`, `set_gentl_log_fn` — захват камер на Windows через GenTL / Harvesters.

#### 9. Рантайм и диагностика
- `available()`, `abi_version()`, `info()`, `simd_caps()`, `set_num_threads(n)`, `get_num_threads()`, `NativeUnavailableError`, `__version__`.

### Тесты и бенчмарки

- **Unit-тесты Rust:** `cargo test --lib` (**36 passed, 0 failed**)
- **Тесты Python:** `python -m pytest -q` (**32 passed, 1 skipped** на Windows; тесты Aravis на Linux запускаются с `MARS_ISP_TEST_FAKE_ARAVIS=1`):
  - `tests/test_pipeline.py` — демозаика (`ea`, `malvar5x5`, `rcd`, `ahd`), фильтры Bayer, `finish_still_rgb`, `IspPipeline`, `IspWorkspace`, кодирование PNG/JPEG/DNG, `RawStacker`
  - `tests/test_optics.py` — `remap`, `resize`, `rotate`, `polar_unwrap`, `align_sad`, `blend_feather`, построители карт fisheye и развёртки 360°
  - `tests/test_extensions.py` — `defringe`, `denoise_chroma`, `auto_wb_lift`, `neutralize_clipped`, `gaussian_blur`, `sobel`, `erode`, `dilate`, `richardson_lucy`, `noise_sigma`
  - `tests/test_config_and_hygiene.py` — `__version__`, `abi_version()`, `simd_caps()`, `set_num_threads()`, структуры конфигурации ABI v4
  - `tests/test_aravis.py` — обнаружение и захват через `libaravis-0.8` на Linux
- **Бенчмарк 20 Мп:** `python tests/bench_mars_isp.py`

---

## Установка (1 команда через `pip`)

Готовые бинарные колёса (`.whl` с уже встроенными `call_camera_isp.dll` / `libcall_camera_isp.so`, без необходимости ставить Rust/Cargo) публикуются в [GitHub Releases](https://github.com/pirat786/mars-isp/releases):

- **Windows (x86_64):**
  ```powershell
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.2/mars_isp-0.10.2-py3-none-win_amd64.whl
  ```
- **Linux (x86_64):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.2/mars_isp-0.10.2-py3-none-manylinux_2_17_x86_64.whl
  ```
- **Raspberry Pi / Linux (ARM64, `aarch64`):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.2/mars_isp-0.10.2-py3-none-manylinux_2_31_aarch64.whl
  ```

Проверка после установки:

```python
import mars_isp

print(mars_isp.__version__)    # "0.10.2"
print(mars_isp.available())    # True
print(mars_isp.abi_version())  # версия C ABI (4)
print(mars_isp.info())         # версия, ABI, путь к библиотеке, потоки, SIMD (AVX2/NEON)
print(mars_isp.discover())     # [(id, protocol, serial), ...] либо None
```

---

## Сборка из исходников (Development Build)

В окружении проекта установите пакет и соберите нативную библиотеку:

```sh
python -m pip install .
cargo build --locked --release
```

Укажите абсолютный путь к собранной библиотеке через `MARS_ISP_LIBRARY` или установите её в `~/.local/lib` на Linux. На Windows `call_camera_isp.dll` автоматически подхватывается из пакета `mars_isp`.

```python
import mars_isp

print(mars_isp.available())    # доступен ли нативный ISP
print(mars_isp.abi_version())  # версия C ABI (4)
print(mars_isp.info())         # диагностика рантайма (потоки, SIMD, путь к DLL/SO)
```

### Сборка на Raspberry Pi (64-битный Linux)

```sh
cargo build --locked --release
install -Dm755 target/release/libcall_camera_isp.so "$HOME/.local/lib/libcall_camera_isp.so"
```

### Проверка на Windows

```powershell
python -m pip install .
cargo build --locked --release
$env:MARS_ISP_LIBRARY = (Resolve-Path target/release/call_camera_isp.dll).Path
```

---

## Aravis: обнаружение и захват RAW на Linux

Нативный адаптер загружает системную библиотеку `libaravis-0.8.so.0` при первом обращении к Aravis. Для цветового ISP она не требуется. Заголовок C ABI находится в `include/aravis_capture.h`.

- `call_camera_aravis_discover_v1` возвращает ID, протокол и серийный номер обнаруженных камер через callback без открытия камеры.
- `call_camera_aravis_capture_v1` получает один сырой кадр с конечным таймаутом `timeout_us > 0`.

```python
from mars_isp import AravisBackend

backend = AravisBackend()
with backend.Camera.new(backend.get_device_id(0)) as camera:
    camera.set_string("PixelFormat", "BayerRG8")
    camera.configure_software_trigger(False)
    with camera.create_capture_stream(8) as stream:
        camera.start_acquisition()
        try:
            frame = stream.timeout_pop_buffer(2_000_000)
            if frame is not None:
                with frame:
                    raw = frame.get_data()
        finally:
            camera.stop_acquisition()
```

- Для настройки камеры: `camera.pick_capture_format(prefer_10bit=True/False, prefer_bits=12|10|8)`, `camera.apply_capture_controls(shutter=10000, gain=1.0, reverse_x=False, reverse_y=False)`, `camera.apply_normalized_roi((x0, y0, x1, y1))`.
- Для Windows GenTL: `GentlAravis`, `discover_cti_files()`, `register_cti_dirs(*dirs)`.
- Тест со встроенной камерой Aravis на Linux: `MARS_ISP_TEST_FAKE_ARAVIS=1 python -m pytest tests/test_aravis.py -q`.

### Кодирование JPEG, PNG и DNG

- `encode_jpeg(frame, quality=70, bgr=False, full_chroma=False, dpi=None, strict=False)` / `save_jpeg(path, frame, ...)` — кроссплатформенный параллельный JPEG-кодировщик на Rust (DRI/RST по полосам, метаданные DPI и прямая запись в файл).
- `encode_png(frame, level=1, dpi=None, px_per_meter=None, strict=False)` / `save_png(path, frame, ...)` / `encode_png16_gray(raw, level=3)` — параллельный PNG-кодировщик для `Gray8`/`Gray16`, `RGB8`/`RGB16`, `RGBA8`/`RGBA16` с адаптивным фильтром (`level >= 6`), потоковой записью `IDAT` и чанком `pHYs`.
- `write_dng(path, plane, kind="rggb", white_level=1023, black_level=0.0, camera_model=..., camera_make=..., color_matrix=..., as_shot_neutral=..., illuminant=21, orientation=1)` — запись 16-битного Bayer DNG (поддерживает скалярный и 4-канальный `black_level`).

### Конвейер `IspPipeline`, потоки и zero-alloc

Любой этап можно вызывать отдельно или собрать в единый настраиваемый конвейер через `IspPipeline` (включая готовые пресеты `IspPipeline.standard()` для обычной оптики и `IspPipeline.fisheye()` для кругового fisheye):

- `set_num_threads(n)` задаёт верхнюю границу вместе с вызывающим потоком. `get_num_threads()` возвращает лимит, а не число одновременно занятых ядер. При `n=0` действует положительное значение `MARS_ISP_THREADS` (читается один раз), иначе используется доступный процессу параллелизм ОС без потолка в 8 потоков. Для небольших задач число участников уменьшается с учётом объёма работы и числа независимых блоков. Ручная настройка имеет приоритет и может превысить число доступных процессоров.
- Для Raspberry Pi 5 под Linux задайте `MARS_ISP_THREADS=2 python app.py`, чтобы ограничить библиотеку двумя потоками. Для привязки всего процесса к двум разрешённым CPU при запуске используйте `taskset -c 0,1 python app.py`. Для проверки масштабирования на собственном фото выполните `python tests/bench_threads.py target/release/libcall_camera_isp.so photo.png`.
- `auto_wb_lift(rgb, matrix, white_level, ...)` — расчёт автобаланса белого (по кольцу fisheye или всему кадру при `ring=(0.0, 1.0)`) и усиления тёмных кадров с настраиваемыми `wb_floor`, `wb_ceil`, `gain_min`, `gain_max`, `lift_max`, `lift_deadband`.
- `neutralize_clipped(rgb, white_level, gains, green_frac=0.98)` — нейтрализация пересвеченных пикселей матрицы.
- `flip_rgb(frame, hflip=False, vflip=False, out=None)`, `denoise_chroma(..., out=None)`, `correct_defect_pixels(..., out=None)` — поддерживают переиспользование выходного буфера без аллокаций.

```python
import mars_isp
from mars_isp import IspPipeline, IspWorkspace

mars_isp.set_num_threads(0)  # auto
ws = IspWorkspace()

pipe = IspPipeline.standard(
    raw_steps=("hotpix", "dpc"),        # любой порядок или () для пропуска
    demosaic="rcd",                      # ea | malvar5x5 | rcd | ahd
    post_steps=("chroma_nr", "defringe"),
    defringe_params={"bright_lo": 0.30}, # тонкая настройка фильтров
    linear_hook=lambda rgb: rgb,         # свой фильтр до sRGB LUT
    post_hook=lambda img: img,           # свой фильтр после sRGB
)
rgb = pipe.run(raw_bayer, pattern="RGGB", white_level=1023.0, workspace=ws)
```
