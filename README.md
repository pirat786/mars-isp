# mars-isp (Mars Native ISP & Aravis Capture)

[English](#english) | [Русский](#русский)

---

## English

High-performance native RAW/RGB image processing (ISP) and Linux USB3 Vision / GenICam capture library written in **Rust** with **x86_64 AVX2**, **ARM64 NEON**, and multi-threaded processing, exposed to **Python (NumPy)** via zero-copy `ctypes` ABI.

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

#### 3. Pipeline, Zero-Alloc `uint16`, Geometry & 4K Encode Benchmarks (`v0.10.0`, `tests/bench_mars_isp.py`)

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
| **`encode_png` (`4K realistic`, `lvl=1` / `lvl=9`)** | **9.65 / 24.90 ms** | **20.16 / 70.72 ms** | **37.66 / 57.88 ms** | Adaptive `lvl=9` shrinks `2.42 MB → 0.04 MB` |
| **`encode_png` (`4K noise`, `lvl=1` / `lvl=9`)** | **55.38 / 95.01 ms** | **107.29 / 212.03 ms** | **151.20 / 252.62 ms** | Multi-IDAT parallel deflate |
| **`encode_jpeg` (`4K noise`, `q=85`)** | **23.54 ms** | **50.08 ms** | **59.42 ms** | Parallel DRI/RST baseline JPEG |

### Tests & Benchmarks

- **Rust unit tests:** `cargo test --locked` (**35 passed, 0 failed**)
- **Python test suite:** `python -m pytest tests -q` (**30 passed, 1 skipped** on Windows; Aravis capture tests run on Linux with `MARS_ISP_TEST_FAKE_ARAVIS=1`):
  - `tests/test_pipeline.py` — demosaicing (`ea`, `malvar5x5`, `rcd`, `ahd`), Bayer filters, `finish_still_rgb`, `IspPipeline`, `IspWorkspace`, PNG/JPEG/DNG encoding, `RawStacker`
  - `tests/test_optics.py` — `remap`, `resize`, `rotate`, `polar_unwrap`, `align_sad`, `blend_feather`, fisheye & borehole 360° map builders
  - `tests/test_extensions.py` — `defringe`, `denoise_chroma`, `auto_wb_lift`, `neutralize_clipped`, `gaussian_blur`, `sobel`, `erode`, `dilate`, `richardson_lucy`, `noise_sigma`
  - `tests/test_config_and_hygiene.py` — `__version__`, `abi_version()`, `simd_caps()`, `set_num_threads()`, ABI v4 config structs
  - `tests/test_aravis.py` — Linux `libaravis-0.8` discovery and capture
- **20 MP Performance Benchmark:** `python tests/bench_mars_isp.py`

---

## Русский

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

#### 3. Замеры конвейера, zero-alloc `uint16`, геометрии и 4K-кодирования (`v0.10.0`, `tests/bench_mars_isp.py`)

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
| **`encode_png` (`4K реалист.`, `lvl=1` / `lvl=9`)** | **9.65 / 24.90 мс** | **20.16 / 70.72 мс** | **37.66 / 57.88 мс** | Адаптивный `lvl=9` сжимает `2.42 МБ → 0.04 МБ` |
| **`encode_png` (`4K шум`, `lvl=1` / `lvl=9`)** | **55.38 / 95.01 мс** | **107.29 / 212.03 мс** | **151.20 / 252.62 мс** | Полосный параллельный deflate |
| **`encode_jpeg` (`4K шум`, `q=85`)** | **23.54 мс** | **50.08 мс** | **59.42 мс** | Параллельный JPEG с DRI/RST |

### Тесты и бенчмарки

- **Unit-тесты Rust:** `cargo test --locked` (**35 passed, 0 failed**)
- **Тесты Python:** `python -m pytest tests -q` (**30 passed, 1 skipped** на Windows; тесты Aravis на Linux запускаются с `MARS_ISP_TEST_FAKE_ARAVIS=1`):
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
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.0/mars_isp-0.10.0-py3-none-win_amd64.whl
  ```
- **Linux (x86_64):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.0/mars_isp-0.10.0-py3-none-manylinux_2_17_x86_64.whl
  ```
- **Raspberry Pi / Linux (ARM64, `aarch64`):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.10.0/mars_isp-0.10.0-py3-none-manylinux_2_31_aarch64.whl
  ```

Проверка после установки:

```python
import mars_isp

print(mars_isp.__version__)    # "0.10.0"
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

- `set_num_threads(n)` / `get_num_threads()` (или переменная окружения `MARS_ISP_THREADS`) — управление числом рабочих потоков Rust (`0` сбрасывает на авто).
- `auto_wb_lift(rgb, matrix, white_level, ...)` — расчёт автобаланса белого (по кольцу fisheye или всему кадру при `ring=(0.0, 1.0)`) и усиления тёмных кадров с настраиваемыми `wb_floor`, `wb_ceil`, `gain_min`, `gain_max`, `lift_max`, `lift_deadband`.
- `neutralize_clipped(rgb, white_level, gains, green_frac=0.98)` — нейтрализация пересвеченных пикселей матрицы.
- `flip_rgb(frame, hflip=False, vflip=False, out=None)`, `denoise_chroma(..., out=None)`, `correct_defect_pixels(..., out=None)` — поддерживают переиспользование выходного буфера без аллокаций.

```python
import mars_isp
from mars_isp import IspPipeline, IspWorkspace

mars_isp.set_num_threads(8)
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
