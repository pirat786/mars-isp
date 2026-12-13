"""Reproducible release measurements for fused operations, Malvar and lazy ISP."""
import argparse
import ctypes as ct
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from bench_report import fingerprint, metrics
from bench_memory import rss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mars_isp as m
from mars_isp._ffi import _bayer_pattern_id, _require_fn
from mars_isp.ops.raw import _BAYER_ARGS


def command(*args):
    if not shutil.which(args[0]):
        return None
    try:
        return subprocess.check_output(args, timeout=5, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def board():
    status = {}
    for key, name in (("temperature_mC", "thermal/thermal_zone0/temp"),
                      ("frequency_khz", "cpufreq/policy0/scaling_cur_freq")):
        path = Path("/sys/class" if key.startswith("temp") else "/sys/devices/system/cpu") / name
        if path.is_file():
            status[key] = path.read_text().strip()
    if shutil.which("vcgencmd"):
        status["throttle"] = command("vcgencmd", "get_throttled")
    return status


def metadata():
    versions = {}
    for name in ("numpy", "opencv-python", "opencv-python-headless", "pillow", "scipy", "scikit-image"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    lib = Path(m.info()["library_path"])
    return dict(os=platform.platform(), cpu=platform.processor(), arch=platform.machine(),
                python=platform.python_version(), logical_cpus=os.cpu_count(),
                versions=versions, rustc_on_host=command("rustc", "-Vv"), info=m.info(),
                library=fingerprint(lib), library_bytes=lib.stat().st_size,
                manifest=fingerprint(ROOT/"Cargo.toml"), lock=fingerprint(ROOT/"Cargo.lock"),
                board_before=board())


def run(args):
    report = metadata()
    report.update(build_command=args.build_command, runs=args.runs, warmups=2, seed=42, results=[])
    limit = m.get_num_threads()

    def bench(name, src, fn, path, batch=1):
        times = []
        for i in range(args.runs + 2):
            start = perf_counter_ns()
            for _ in range(batch):
                fn()
            elapsed = (perf_counter_ns()-start)/1e6/batch
            if i >= 2:
                times.append(elapsed)
        row = dict(name=name, shape=src.shape, input_sha256=hashlib.sha256(src).hexdigest(),
                   path=path, limit=m.get_num_threads(), batch=batch, process_peak_bytes=rss()[1],
                   **metrics(times, src.shape[0]*src.shape[1]))
        report["results"].append(row)
        print(name, src.shape, path, row["limit"], round(row["median_ms"], 4), flush=True)

    def points(a):
        dst = np.empty_like(a)
        ref = a > 127
        mask, hits = m.threshold_count(a, 127, out=dst)
        assert hits == np.count_nonzero(ref) and np.array_equal(mask, ref.astype("B")*255)
        batch = 16 if a.size < 100000 else 1
        bench("threshold_count", a, lambda: m.threshold_count(a, 127, out=dst), "Rust/out", batch)
        bench("threshold_count", a, lambda: m.threshold_count(a, 127), "Rust/alloc", batch)
        def numpy_count():
            values = (a > 127).astype("B")*255
            return values, np.count_nonzero(values)
        bench("threshold_count", a, numpy_count, "NumPy/alloc", batch)

    rng = np.random.default_rng(42)
    m.set_num_threads(min(8, limit))
    for w, h in [(640,480), (1920,1080), (3840,2160), (5000,4000), (641,479), (17,2048)]:
        points(rng.integers(0, 256, (h, w), dtype="B"))
    for v in (0, 255):
        points(np.full((480,640), v, "B"))

    gray = rng.integers(0, 256, (480, 640), dtype="B")
    def numpy_median():
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(gray, 1, mode="edge"), (3, 3))
        return np.median(windows, axis=(-2,-1)).astype("B")

    filters = {"Mars": lambda: m.median_blur(gray, 3, strict=True), "NumPy": numpy_median}
    if importlib.util.find_spec("scipy"):
        from scipy.ndimage import median_filter
        filters["SciPy"] = lambda: median_filter(gray, 3, mode="nearest")
    if importlib.util.find_spec("PIL"):
        from PIL import Image, ImageFilter
        image = Image.fromarray(gray)
        kernel = ImageFilter.MedianFilter(3)
        filters["Pillow"] = lambda: image.filter(kernel)
    if importlib.util.find_spec("cv2"):
        import cv2
        cv2.setNumThreads(m.get_num_threads())
        filters["OpenCV"] = lambda: cv2.medianBlur(gray, 3)
    if importlib.util.find_spec("skimage"):
        from skimage.filters import median
        footprint = np.ones((3,3), bool)
        filters["scikit-image"] = lambda: median(gray, footprint=footprint, mode="nearest")
    reference = numpy_median()
    for name, fn in filters.items():
        np.testing.assert_array_equal(np.asarray(fn()), reference)
        bench("median3x3", gray, fn, name)

    raw = rng.integers(0, 1024, (1080,1920), dtype="uint16")
    out = np.empty((*raw.shape, 3), dtype=raw.dtype)
    native = _require_fn("mars_isp_demosaic_malvar_v1", _BAYER_ARGS, ct.c_int)
    params = raw.ctypes.data, out.ctypes.data, 1920, 1080, _bayer_pattern_id("RGGB"), 2
    def malvar():
        if native(*params):
            raise RuntimeError("native Malvar failed")
    ref = m.demosaic(raw, "RGGB", method="malvar5x5")
    for threads in (1, 2, 4, 6, 8, 0):
        if threads > limit:
            continue
        m.set_num_threads(threads)
        for scalar in (False, True):
            caps = m.simd_caps()
            if scalar and not caps["avx2"]:
                continue
            cfg = m.Config()
            cfg.runtime.simd = "scalar" if scalar else "auto"
            cfg.runtime.threads = threads
            path = "NEON" if caps["neon"] else "AVX2" if caps["avx2"] and not scalar else "scalar"
            with cfg.active():
                malvar()
                np.testing.assert_array_equal(out, ref)
                bench("malvar/native", raw, malvar, path)
                if not scalar:
                    bench("malvar/public", raw, lambda: m.demosaic(raw, "RGGB", method="malvar5x5"), path)
    m.set_num_threads(min(8, limit))
    report["files"] = []
    for path in args.images:
        rgb = np.asarray(m.imread(path))
        report["files"].append(fingerprint(path))
        points(np.ascontiguousarray(rgb[..., 1]))
        crop = np.ascontiguousarray(rgb[:480, :640])
        plane = np.empty(crop.shape[:2], dtype="uint16")
        for y, x, c in [(0,0,0),(0,1,1),(1,0,1),(1,1,2)]:
            plane[y::2,x::2] = crop[y::2,x::2,c].astype("uint16")*4
        pipe = m.IspPipeline(raw_only=True, raw_steps=())
        maps = m.compose_maps(320, 240, [("crop", 8, 8), ("rotate", 1., 160, 120)])
        for label, geometry, norm in [("preview", None, None), ("warp", maps, None),
                                     ("model", maps, dict(width=160, height=120, swap_rb=True))]:
            ws = m.IspWorkspace()
            def series():
                return next(pipe.run_stream([plane], maps=geometry, normalize=norm, workspace=ws))
            expected = pipe.run(plane)
            if geometry:
                expected = m.remap(expected, *geometry)
            if norm:
                expected = m.resize_normalize(expected, **norm)
            np.testing.assert_array_equal(series(), expected)
            bench(label, plane, series, "workspace")
        def file_chain():
            return m.imencode(m.resize(m.imread(path), 640, 480), "png")
        report["files"][-1]["encoded_bytes"] = len(file_chain())
        bench("file/resize/png", rgb, file_chain, "Image")
    report["board_after"] = board()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--build-command", required=True, help="command used for this binary")
    args = parser.parse_args()
    if args.runs < 1 or args.json.exists():
        parser.error("use positive runs and a new report path")
    data = run(args)
    with args.json.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)
