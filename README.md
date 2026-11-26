# Mars Stream ISP

Библиотека объединяет баланс белого, цветовую матрицу и тоновую LUT в один проход по RGB8. На ARM64 используется NEON. Python-пакет также даёт доступ к обнаружению камер Aravis и чтению Bayer8 из открытого потока.

## Подключение из Python

В окружении проекта установите пакет из этого репозитория.

```sh
python -m pip install .
cargo build --locked --release
```

Укажите абсолютный путь к собранной библиотеке через `MARS_ISP_LIBRARY` или установите её в `~/.local/lib` на Linux, как описано ниже. Пакет Python и нативная сборка устанавливаются отдельно.

```python
import mars_isp

print(mars_isp.available())  # доступен ли нативный RGB8 ISP
print(mars_isp.discover())   # [(id, protocol, serial), ...] либо None
```

`discover()` возвращает пустой список, если камер нет, и `None`, если нативное обнаружение недоступно. На Linux для обнаружения нужен системный Aravis 0.8.

`mars_isp.try_apply(cv2, src, dst, matrix, wb, tone)` пишет в переданный буфер RGB8. Перед первым применением пакет проверяет цветовую матрицу на всех 16 777 216 входных RGB8 цветах относительно OpenCV. Пока проверка выполняется, при несовпадении или отсутствии нативного модуля метод возвращает `False` и вызывающий может применить свои операции OpenCV. Форматы аргументов описаны в docstring. Можно передать `log=print` для диагностики.

`NativeBayerStream.open(stream, width, height)` принимает поток из `AravisCamera.create_capture_stream()` с форматом Bayer8. Перед первым чтением сравните тот же буфер через `reader.verify(arv_buffer, reference, scratch)` и проверьте `reader.verified`. Затем вызывайте `reader.read_into(plane)` из потока захвата. При пересоздании потока понадобится новый reader. Управление камерой и JPEG остаются на стороне вызывающего проекта.

### RAW and preview operations

- `demosaic(raw, pattern, out=None)` converts 2D uint8 or uint16 Bayer into RGB using edge-aware interpolation. The four Bayer patterns are RGGB, BGGR, GRBG and GBRG. No OpenCV import is needed.
- `unpack_mono10(data, width, height, padding=0)` returns a uint16 Bayer plane for the Mars packed format with four high bytes and one shared low-bit byte. Both Bayer operations return `None` if the corresponding native symbol is unavailable.
- `apply_preview(src, dst, matrix, gains, *, lift=1.0, gamma=1.0, curve=None, cv=None)` builds the white-balance and tone tables and applies the native RGB8 ISP. Pass `cv=cv2` to preserve the OpenCV parity check. Omit it to use the library's Q10 matrix arithmetic without OpenCV. `preview_tables(...)` also makes the same tables available to callers that implement their own fallback.

## Сборка на Raspberry Pi (64-битный Linux)

```sh
cargo build --locked --release
install -Dm755 target/release/libcall_camera_isp.so "$HOME/.local/lib/libcall_camera_isp.so"
```

Собирать можно на отдельном ARM64 Linux. Файл `libcall_camera_isp.so` должен находиться в `~/.local/lib` пользователя, под которым приложение подключается к Raspberry Pi. Библиотека загружается при следующем запуске стрима. Для отдельного процесса можно задать абсолютный путь через `MARS_ISP_LIBRARY`. Прежняя переменная `CALL_CAMERA_ISP_LIBRARY` также поддерживается.

## Проверка на Windows

```powershell
python -m pip install .
cargo build --locked --release
$env:MARS_ISP_LIBRARY = (Resolve-Path target/release/call_camera_isp.dll).Path
```

В том же PowerShell из корня `call_camera`:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_mars_native_isp.py -q
```

Windows-сборка проверяет совместимость C ABI и пикселей. Доступность Rust для стрима по SSH определяется наличием библиотеки у пользователя на Raspberry Pi.


## Aravis: обнаружение и захват RAW на Linux

Нативный адаптер загружает системную библиотеку libaravis-0.8.so.0 при первом
обращении к Aravis. Для цветового ISP она не требуется. Заголовок C ABI
находится в include/aravis_capture.h.

- call_camera_aravis_discover_v1 возвращает ID, протокол и серийный номер
  обнаруженных камер через callback. Эта операция не открывает камеру.
- call_camera_aravis_capture_v1 получает один сырой кадр с конечным таймаутом,
  возвращает размеры, PFNC и буфер через callback, затем освобождает камеру.
  Буфер нужно скопировать до возврата из callback. Аргумент timeout_us задаётся
  в микросекундах и должен быть больше нуля.
- Коды ошибок объявлены в заголовке. Конкурентные вызовы к адаптеру в одном
  процессе возвращают CALL_CAMERA_ARAVIS_BUSY. Обновление списка Aravis через
  другие биндинги в том же процессе следует сериализовать с вызовами адаптера.

call_camera использует Rust для обнаружения и чтения Bayer8 без уменьшения.
Код получает ArvBuffer из очереди Aravis, пропускает старые кадры и копирует
выбранный байтовый кадр в переиспользуемый буфер приложения. Буферы Aravis
сразу возвращаются в очередь захвата. Python проверяет совпадение первого
кадра каждого сеанса и возвращается к GI при несовпадении или неподдерживаемом
формате. Для сравнения с GI на Raspberry Pi задайте
CALL_CAMERA_RUST_BAYER_STREAM=0. Управление камерой, уменьшенное превью,
штатные снимки и сохранение файлов продолжают работать по прежнему пути.

### Управление камерой без PyGObject

На Linux `AravisBackend()` обнаруживает устройства, а `AravisCamera(device_id)` открывает выбранную камеру. Доступны чтение и запись GenICam-полей, размеры сенсора, ROI, binning, настройка программного триггера и создание очереди кадров в Rust. Вызовы к одной камере выполняйте последовательно.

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

Для настройки Mars вызовите `camera.pick_capture_format(prefer_10bit=True)` для снимка или с `False` для превью. `camera.apply_capture_controls(shutter=10000, gain=1.0)` применяет параметры. `camera.apply_normalized_roi((x0, y0, x1, y1))` выравнивает область по инкрементам сенсора, сохраняет фазу Bayer и возвращает фактический ROI в пикселях. При неподдерживаемом ROI возвращается `None`.

Для смены ROI остановите захват и закройте прежнюю очередь, задайте ROI и создайте новую очередь. Linux-тест со встроенной камерой Aravis запускается через `MARS_ISP_TEST_FAKE_ARAVIS=1 python -m unittest discover -s tests`. Укажите путь к собранной библиотеке через `MARS_ISP_LIBRARY`.

### Кодирование JPEG

На Linux `encode_jpeg(frame, quality=70, bgr=False, full_chroma=False)` использует системную `libturbojpeg.so.0`. Для превью предусмотрена субдискретизация 4:2:0, для снимка с `full_chroma=True` — 4:4:4. Функция принимает непрерывный RGB8/BGR8 массив и возвращает JPEG либо `None`, если кодировщик недоступен.
