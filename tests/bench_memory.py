"""Compare ISP builds in fresh processes. No NumPy, Pillow or psutil required."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from bench_native import photo_raw10, read_photo
from bench_report import fingerprint, metrics


def rss():
    """Current and peak resident bytes, including native allocations."""
    if sys.platform == "win32":
        from ctypes.wintypes import DWORD, HANDLE

        class Counters(ct.Structure):
            _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t),
                        ("current", ct.c_size_t), ("other", ct.c_size_t * 6)]

        process = ct.windll.kernel32.GetCurrentProcess
        process.restype = HANDLE
        query = ct.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [HANDLE, ct.POINTER(Counters), DWORD]
        counters = Counters()
        if not query(process(), ct.byref(counters), ct.sizeof(counters)):
            raise ct.WinError()
        return counters.current, counters.peak
    status = Path("/proc/self/status").read_text().splitlines()
    sizes = {line.split()[0]: int(line.split()[1]) * 1024 for line in status
             if line.startswith(("VmRSS:", "VmHWM:"))}
    return sizes["VmRSS:"], sizes["VmHWM:"]


def worker(library, raw, width, height, runs, threads, mode):
    os.environ["MARS_ISP_LIBRARY"] = library
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mars_isp as mars

    limit = mars.set_num_threads(int(threads))
    if not Path(mars.info()["library_path"]).samefile(library):
        raise RuntimeError("Unexpected native library")
    w, h = int(width), int(height)
    frame = mars.Image(w, h, dtype="uint16")
    with open(raw, "rb") as stream:
        if stream.readinto(frame.buffer) != frame.nbytes:
            raise ValueError("Incomplete RAW frame")
    pipe = mars.IspPipeline(raw_only=mode == "raw_only")
    ws = mars.IspWorkspace()
    start_rss, start_peak = rss()
    samples = []
    for i in range(int(runs) + 2):
        start = perf_counter_ns()
        result = pipe.run(frame, workspace=ws)
        elapsed = (perf_counter_ns() - start) / 1e6
        if i == 0:
            cold = elapsed
            first_rss, first_peak = rss()
            digest = hashlib.sha256(result.buffer).hexdigest()
        elif i >= 2:
            samples.append(elapsed)
    current, peak = rss()
    if digest != hashlib.sha256(result.buffer).hexdigest():
        raise RuntimeError("Output changed after warmup")
    print(json.dumps(dict(mode=mode, threads=limit, cold_ms=cold, output_sha256=digest,
                          start_rss=start_rss, start_peak=start_peak, first_rss=first_rss,
                          first_peak=first_peak, final_rss=current, peak_rss=peak,
                          **metrics(samples, w * h))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 0:
        parser.error("Expected runs >= 1 and threads >= 0")
    builds = {"current": args.library.resolve()}
    if args.baseline:
        builds = {"baseline": args.baseline.resolve(), **builds}
    if args.json and args.json.resolve() in [p.resolve() for p in (*args.images, *builds.values())]:
        parser.error("Choose a separate report path")
    lib = ct.CDLL(str(builds["current"]))
    report = {"builds": {k: dict(**fingerprint(p), bytes=p.stat().st_size)
                         for k, p in builds.items()}, "frames": []}
    print("image mode build cold_ms median_ms peak_MiB final_MiB")
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "input.raw"
        for image in args.images:
            w, h, rgb = read_photo(lib, image)
            raw.write_bytes(memoryview(photo_raw10(lib, w, h, rgb)).cast("B"))
            del rgb
            rows = []
            report["frames"].append(dict(input=fingerprint(image), width=w, height=h, rows=rows))
            for mode in ("raw_only", "isp"):
                reference = None
                for key, path in builds.items():
                    cmd = [sys.executable, __file__, "--worker", str(path), str(raw),
                           str(w), str(h), str(args.runs), str(args.threads), mode]
                    row = json.loads(subprocess.check_output(cmd))
                    if reference is not None and row["output_sha256"] != reference:
                        raise ValueError(f"{image.name} {mode}: outputs differ")
                    reference = row["output_sha256"]
                    rows.append(dict(build=key, **row))
                    print(image.name, mode, key, f"{row['cold_ms']:.3f} {row['median_ms']:.3f}",
                          f"{row['peak_rss']/2**20:.2f} {row['final_rss']/2**20:.2f}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
