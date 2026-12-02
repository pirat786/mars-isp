$ErrorActionPreference = "Stop"

$MarsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CodsDir = Split-Path -Parent (Split-Path -Parent $MarsDir)
$CallCameraBin = Join-Path $CodsDir "call_camera\camera_app\services\mars\bin"
$Server360Pkg = Join-Path $CodsDir "Scvashina\server_360\rpi_node\mars_isp"
$VenvPython = Join-Path $CodsDir "call_camera\venv\Scripts\python.exe"

Write-Host ">>> 1. cargo test"
cargo test --manifest-path (Join-Path $MarsDir "Cargo.toml")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ">>> 2. cargo build --release (Windows x86_64)"
cargo build --locked --release --manifest-path (Join-Path $MarsDir "Cargo.toml")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$DllSrc = Join-Path $MarsDir "target\release\call_camera_isp.dll"
Copy-Item -Force $DllSrc (Join-Path $MarsDir "mars_isp\call_camera_isp.dll")
Write-Host "    Updated mars_isp\call_camera_isp.dll"

if (Test-Path $VenvPython) {
    $hasZig = & $VenvPython -c "import ziglang" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host ">>> 3. cargo build --release (Linux aarch64 via zig)"
        $LinkerCmd = Join-Path $env:TEMP "mars_isp_zig_aarch64.cmd"
        "@echo off`r`n`"$VenvPython`" -m ziglang cc -target aarch64-linux-gnu.2.31 %*" | Set-Content -Encoding ASCII $LinkerCmd
        $env:CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER = $LinkerCmd
        cargo build --locked --release --target aarch64-unknown-linux-gnu --manifest-path (Join-Path $MarsDir "Cargo.toml")
        Remove-Item -ErrorAction SilentlyContinue $LinkerCmd
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        $SoSrc = Join-Path $MarsDir "target\aarch64-unknown-linux-gnu\release\libcall_camera_isp.so"
        if (Test-Path $CallCameraBin) {
            Copy-Item -Force $SoSrc (Join-Path $CallCameraBin "libcall_camera_isp.so")
            Write-Host "    Synced libcall_camera_isp.so -> call_camera"
        }
        if (Test-Path $Server360Pkg) {
            Copy-Item -Force $SoSrc (Join-Path $Server360Pkg "libcall_camera_isp.so")
            Write-Host "    Synced libcall_camera_isp.so -> server_360"
        }
    }
}

if (Test-Path $Server360Pkg) {
    Copy-Item -Force (Join-Path $MarsDir "mars_isp\__init__.py") (Join-Path $Server360Pkg "__init__.py")
    Copy-Item -Force (Join-Path $MarsDir "mars_isp\pipeline.py") (Join-Path $Server360Pkg "pipeline.py")
    Copy-Item -Force (Join-Path $MarsDir "mars_isp\call_camera_isp.dll") (Join-Path $Server360Pkg "call_camera_isp.dll")
    Write-Host "    Synced __init__.py + pipeline.py + call_camera_isp.dll -> server_360"
}

Write-Host ">>> Done!"
