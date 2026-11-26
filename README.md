# Mars Stream ISP

Библиотека объединяет баланс белого, цветовую матрицу и тоновую LUT в один проход по RGB8. На ARM64 используется NEON. Захват кадров, настройки камеры и JPEG выполняет приложение.

Перед включением расширения приложение сверяет цветовую матрицу с OpenCV на всех 16 777 216 входных RGB8 цветах. Пока проверка идёт, при несовпадении или отсутствии библиотеки работает OpenCV.

## Сборка на Raspberry Pi (64-битный Linux)

```sh
cargo build --locked --release
install -Dm755 target/release/libcall_camera_isp.so "$HOME/.local/lib/libcall_camera_isp.so"
```

Собирать можно на отдельном ARM64 Linux. Файл `libcall_camera_isp.so` должен находиться в `~/.local/lib` пользователя, под которым приложение подключается к Raspberry Pi. Библиотека загружается при следующем запуске стрима. Для отдельного тестового процесса можно задать абсолютный путь через `CALL_CAMERA_ISP_LIBRARY`.

## Проверка на Windows

```powershell
cargo build --locked --release
$env:CALL_CAMERA_ISP_LIBRARY = (Resolve-Path target/release/call_camera_isp.dll).Path
```

В том же PowerShell из корня `call_camera`:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_mars_native_isp.py -q
```

Windows-сборка проверяет совместимость C ABI и пикселей. Доступность Rust для стрима по SSH определяется наличием библиотеки у пользователя на Raspberry Pi.
