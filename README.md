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
  - **Hot-pixel removal on Bayer CFA** (`hotpix_cfa`) — 8-neighbor median + MAD outlier rejection directly on `uint8`/`uint16`
  - **RAW Bayer denoising** (`denoise_bayer`) — variance-stabilized Anscombe transform + 5×5 range-weighted bilateral filter
  - **2D Lens Shading Correction** (`lsc_mesh`) — per-channel bilinear gain mesh for Bayer (4ch) or RGB (3ch)
  - **Luma despeckle & sharpen** (`sharpen_y`) — 3×3 spike median suppression + unsharp mask on luminance
  - **Fused RGB finishing** (`finish_still_rgb`, `apply_preview`) — single-pass white balance, 3×3 CCM, radial shading, lift/gamma/sRGB LUT
  - **Defringe & Chroma NR** (`defringe`, `denoise_chroma`)
  - **Packed 10-bit Bayer unpacking** (`unpack_mono10`)
- **Linux USB3 Vision / GenICam Capture** (`AravisBackend`, `AravisCamera`, `NativeBayerStream`) via `libaravis-0.8` + fast JPEG encoding (`encode_jpeg`) via `libturbojpeg.so.0`.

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
  - **Удаление горячих пикселей в RAW Bayer** (`hotpix_cfa`) — 8-соседняя медиана + MAD-порог прямо по `uint8`/`uint16`
  - **Шумоподавление в сыром Bayer** (`denoise_bayer`) — стабилизация дисперсии Анскомба + 5×5 билатеральный фильтр
  - **2D-выравнивание виньетирования по сетке** (`lsc_mesh`) — билинейная коррекция по сетке для Bayer (4 канала) и RGB (3 канала)
  - **Повышение резкости яркости + подавление одиночных выбросов** (`sharpen_y`)
  - **Финишная цветокоррекция RGB в один проход** (`finish_still_rgb`, `apply_preview`) — баланс белого, CCM 3×3, радиальный шейдинг, lift/gamma/sRGB LUT
  - **Подавление цветовой каймы и цветового шума** (`defringe`, `denoise_chroma`)
  - **Распаковка 10-битного упакованного Bayer** (`unpack_mono10`)
- **Захват с камер USB3 Vision / GenICam на Linux** (`AravisBackend`, `AravisCamera`, `NativeBayerStream`) через `libaravis-0.8` и быстрое кодирование JPEG (`encode_jpeg`) через `libturbojpeg.so.0`.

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

---

## Установка (1 команда через `pip`)

Готовые бинарные колёса (`.whl` с уже встроенными `call_camera_isp.dll` / `libcall_camera_isp.so`, без необходимости ставить Rust/Cargo) публикуются в [GitHub Releases](https://github.com/pirat786/mars-isp/releases):

- **Windows (x86_64):**
  ```powershell
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.5.0/mars_isp-0.5.0-py3-none-win_amd64.whl
  ```
- **Linux (x86_64):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.5.0/mars_isp-0.5.0-py3-none-manylinux_2_17_x86_64.whl
  ```
- **Raspberry Pi / Linux (ARM64, `aarch64`):**
  ```sh
  pip install https://github.com/pirat786/mars-isp/releases/download/v0.5.0/mars_isp-0.5.0-py3-none-manylinux_2_31_aarch64.whl
  ```

Проверка после установки:

```python
import mars_isp

print(mars_isp.available())    # True
print(mars_isp.abi_version())  # версия C ABI (3)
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
print(mars_isp.abi_version())  # версия C ABI (3)
print(mars_isp.discover())     # [(id, protocol, serial), ...] либо None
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

- Для настройки Mars: `camera.pick_capture_format(prefer_10bit=True/False)`, `camera.apply_capture_controls(shutter=10000, gain=1.0)`, `camera.apply_normalized_roi((x0, y0, x1, y1))`.
- Тест со встроенной камерой Aravis на Linux: `MARS_ISP_TEST_FAKE_ARAVIS=1 python -m unittest discover -s tests`.

### Кодирование JPEG и PNG (Linux)

- `encode_jpeg(frame, quality=70, bgr=False, full_chroma=False)` использует системную `libturbojpeg.so.0` (4:2:0 для превью, 4:4:4 при `full_chroma=True`).
- `encode_png(frame, level=1)` выполняет параллельную фильтрацию строк (`Sub`) и многопоточное deflate-сжатие через системную `libz.so.1` для `RGB8` и `RGB16`.

### Дополнительные функции и декларативный `IspPipeline`

Любой этап можно вызывать отдельно или собрать в единый настраиваемый конвейер через `IspPipeline`:

- `auto_wb_lift(rgb, matrix, white_level, use_ccm=True, gains=None, ring=(0.32, 0.78), chroma_max=0.22, target_med=0.16)` — расчёт автобаланса белого (по кольцу fisheye или всему кадру при `ring=(0.0, 1.0)`) и усиления тёмных кадров.
- `neutralize_clipped(rgb, white_level, gains)` — нейтрализация пересвеченных пикселей матрицы.
- `flip_rgb(frame, hflip=False, vflip=False)` — многопоточное отражение `RGB8`/`RGB16`.

```python
from mars_isp import IspPipeline

pipe = IspPipeline(
    raw_steps=("hotpix", "dpc"),        # любой порядок или () для пропуска
    demosaic="rcd",                      # ea | malvar5x5 | rcd | ahd
    ring=(0.0, 1.0),                     # (0.0, 1.0) = весь кадр; (0.32, 0.78) = fisheye-кольцо
    post_steps=("chroma_nr", "defringe"),
    linear_hook=lambda rgb: rgb,         # свой фильтр до sRGB LUT
    post_hook=lambda img: img,           # свой фильтр после sRGB
)
rgb = pipe.run(raw_bayer, pattern="RGGB", white_level=1023.0)
```
