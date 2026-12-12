"""Compare 1080p packed RAW kernels and metering to NumPy on identical inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from bench_report import fingerprint, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def numpy_unpack(src, dst, bits, mipi):
    group = 2 if bits == 12 else 4
    rows = src.reshape(-1, group * bits // 8).astype(np.uint16)
    out = dst.reshape(-1, group)
    for i in range(group):
        offset = i * (bits - 8 if mipi else bits)
        pos, shift = divmod(offset, 8)
        if mipi:
            pos += group
        val = rows[:, pos] >> shift
        if pos + 1 < rows.shape[1]:
            val |= rows[:, pos + 1] << (8 - shift)
        if mipi:
            out[:, i] = (rows[:, i] << (bits - 8)) | (val & ((1 << (bits - 8)) - 1))
        else:
            if bits + shift > 16:
                val |= rows[:, pos + 2] << (16 - shift)
            out[:, i] = val & ((1 << bits) - 1)
    return dst


def measure(fn, runs):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns() - start) / 1e6)
    return metrics(samples, 1920 * 1080)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--runs", type=int, default=31)
    args = parser.parse_args()
    library = Path(mars.info()["library_path"])
    if args.runs < 1 or args.json and args.json.resolve() in (library.resolve(),
                                                             args.image and args.image.resolve()):
        parser.error("Expected positive runs and a separate output file")
    rng = np.random.default_rng(42)
    h, w = 1080, 1920
    rows = {}
    report = dict(numpy=np.__version__, library=fingerprint(library), rows=rows)
    for bits, mipi in [(10, True), (12, True), (14, True), (12, False), (14, False)]:
        key = f"mipi{bits}" if mipi else f"raw{bits}le"
        src = rng.integers(256, size=h * w * bits // 8, dtype=np.uint8)
        dst = np.empty((h, w), np.uint16)
        ref = np.empty_like(dst)
        np.testing.assert_array_equal(mars.unpack_raw(src, w, h, key, out=dst),
                                      numpy_unpack(src, ref, bits, mipi))
        rows[key] = dict(input_sha256=hashlib.sha256(src).hexdigest(),
                         numpy=measure(lambda: numpy_unpack(src, ref, bits, mipi), args.runs))
        for threads in (1, 8):
            mars.set_num_threads(threads)
            rows[key][str(threads)] = measure(lambda: mars.unpack_raw(src, w, h, key, out=dst), args.runs)
            np.testing.assert_array_equal(dst, ref)
    if args.image:
        img = mars.imread(args.image)
        if img.shape[0] < h or img.shape[1] < w:
            parser.error("Expected an RGB image of at least 1920x1080")
        rgb = np.asarray(img)[:h, :w]
        plane = rgb[:, :, 1].astype(np.uint16)
        plane[::2, ::2] = rgb[::2, ::2, 0]
        plane[1::2, 1::2] = rgb[1::2, 1::2, 2]
        plane *= 4
        report["image"] = fingerprint(args.image)
        dark = np.full((h, w), 12, dtype=np.float32)
        flat = rng.integers(300, 850, size=(h, w)).astype(np.float32)
        out = np.empty_like(plane)

        def calibrate():
            return mars.calibrate_raw(plane, dark=dark, flat=flat, white_level=1023, out=out)

        def numpy_calibrate():
            signal = np.maximum(plane.astype(float) - dark, 0)
            field = flat.astype(float) - dark
            for y in range(2):
                for x in range(2):
                    tile = field[y::2, x::2]
                    signal[y::2, x::2] *= np.minimum(tile.mean() / tile, 4)
            return np.minimum(np.floor(signal + 0.5), 1023).astype(np.uint16)

        np.testing.assert_array_equal(calibrate(), numpy_calibrate())
        rows["calibration"] = dict(native=measure(calibrate, args.runs),
                                   numpy=measure(numpy_calibrate, args.runs))
        result = mars.recommend_exposure(plane, 1000)
        np.testing.assert_allclose([result["brightness"], result["clipped_fraction"]],
                                   [plane.mean()/1023, (plane >= 1003).mean()])
        rows["exposure"] = dict(native=measure(lambda: mars.recommend_exposure(plane, 1000), args.runs),
                                numpy_stats=measure(lambda: (plane.mean()/1023, (plane >= 1003).mean()), args.runs))
    for key, row in rows.items():
        print(key, {k: round(v["median_ms"], 4) for k, v in row.items() if isinstance(v, dict)})
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
