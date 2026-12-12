"""Compare two installed project trees in isolated processes, including peak RSS."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np


def peak_mib():
    if sys.platform != "win32":
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1048576 if sys.platform == "darwin" else 1024)
    from ctypes import wintypes as wt

    class Counters(ct.Structure):
        _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                    ("other", ct.c_size_t * 7)]

    current = ct.windll.kernel32.GetCurrentProcess
    current.restype = wt.HANDLE
    query = ct.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
    info = Counters()
    if not query(current(), ct.byref(info), ct.sizeof(info)):
        raise ct.WinError()
    return info.peak / 1048576


def worker(tree, source, clip, repeats, reuse, flip):
    sys.path.insert(0, tree)
    import mars_isp as mars
    mars.set_num_threads(8)
    raw = np.load(source, allow_pickle=False)
    cfg = mars.Config()
    cfg.runtime.reuse_buffers = reuse
    cfg.isp.white_level = 255 if raw.itemsize == 1 else 1023
    cfg.isp.do_neutralize_clipped = clip
    if flip:
        cfg.enable_step("flip")
        cfg.isp.hflip = flip in ("h", "hv")
        cfg.isp.vflip = flip in ("v", "hv")
    out = cfg.run(raw)
    digest = hashlib.sha256(out).hexdigest()
    del out
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        out = cfg.run(raw)
        samples.append((perf_counter_ns() - start) / 1e6)
        del out
    print(json.dumps(dict(sha256=digest, median_ms=round(statistics.median(samples), 3),
                          peak_mib=round(peak_mib(), 2), samples_ms=samples)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--previous", required=True, type=Path, help="Trusted previous tree with its native library")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--current-first", action="store_true")
    parser.add_argument("--repeat-image", action="store_true",
                        help="Tile the PNG for synthetic sizes larger than the original")
    parser.add_argument("--flip-matrix", action="store_true",
                        help="Measure each orientation with and without workspace reuse on Bayer10")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import mars_isp as mars
    im = mars.imread(args.image)
    height, width, channels = im.shape
    w, h = args.width, args.height
    if (args.repeats < 1 or min(w, h) < 16 or channels < 3
            or (not args.repeat_image and (w > width or h > height))
            or args.json and args.json.resolve() == args.image.resolve()):
        parser.error("Check RGB crop, positive repeats and distinct report path")
    rgb = np.frombuffer(im.buffer, np.uint8).reshape(im.shape)
    if args.repeat_image:
        rgb = np.tile(rgb, ((h+height-1)//height, (w+width-1)//width, 1))
        height, width = rgb.shape[:2]
    x, y = (width - w)//2, (height - h)//2
    rgb = rgb[y:y+h, x:x+w]
    raw = rgb[..., 1].copy()
    raw[::2, ::2] = rgb[::2, ::2, 0]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    report = dict(image=args.image.name, sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                  width=w, height=h, repeat_image=args.repeat_image, threads=8, numpy=np.__version__, rows=[])
    variants = [("previous", args.previous.resolve()), ("current", root)]
    if args.current_first:
        variants.reverse()
    report["current_first"] = args.current_first
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "raw.npy"
        cases = [(8, 0, 0, ""), (10, 1, 0, ""), (10, 0, 0, ""), (10, 0, 1, "h")]
        if args.flip_matrix:
            cases = [(10, 0, reuse, flip) for reuse in (0, 1) for flip in ("", "h", "v", "hv")]
        for bits, clip, reuse, flip in cases:
            np.save(source, raw if bits == 8 else raw.astype(np.uint16)*4)
            row = dict(bits=bits, neutralize=clip, reuse_buffers=reuse, flip=flip, reuse_and_flip=int(bool(reuse and flip)))
            for name, tree in variants:
                env = os.environ.copy()
                if name == "previous":
                    env.pop("MARS_ISP_LIBRARY", None)
                    env.pop("CALL_CAMERA_ISP_LIBRARY", None)
                output = subprocess.check_output(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", str(tree), str(source), str(clip),
                     str(args.repeats), str(reuse), flip or "none"], env=env, cwd=tree, text=True)
                row[name] = json.loads(output)
            if row["previous"]["sha256"] != row["current"]["sha256"]:
                raise AssertionError(f"Image mismatch at {bits=} {clip=} {reuse=} {flip=}")
            print(bits, clip, reuse, flip or "none", [(row[n]["median_ms"], row[n]["peak_mib"])
                                    for n in ("previous", "current")], flush=True)
            report["rows"].append(row)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], sys.argv[3], bool(int(sys.argv[4])), int(sys.argv[5]), bool(int(sys.argv[6])),
               "" if sys.argv[7] == "none" else sys.argv[7])
    else:
        main()
