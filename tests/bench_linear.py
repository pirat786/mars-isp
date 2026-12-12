"""Paired native vs NumPy linear RGB benchmarks with numerical checks."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars



GAINS = np.array([1.62, 1, 1.37], np.float32)
M = np.array([[1.25, -.18, -.07], [-.08, 1.19, -.11], [-.04, -.23, 1.27]], np.float32)
EXPOSURE = np.float32(.85)


def reference(src, white=255, gains=GAINS, matrix=M, exposure=EXPOSURE, threshold=.7):
    wb = np.multiply(src, gains, dtype=np.float32)
    np.clip(wb, 0, white, out=wb)
    r, g, b = wb.transpose(2, 0, 1)
    out = np.empty_like(wb)
    hi = g > np.float32(threshold) * np.float32(white)
    for i, row in enumerate(matrix):
        channel = row[0]*r + row[1]*g + row[2]*b
        if i != 1:
            np.maximum(channel, wb[..., i], where=hi, out=channel)
        np.clip(channel, 0, white, out=out[..., i])
    out *= exposure
    return np.clip(out, 0, white, out=out)


def measure(src, runs):
    lut = np.arange(256, dtype=np.uint8)
    def native():
        return mars.apply_linear_rgb(src, GAINS, M, exposure=EXPOSURE, white_level=255)

    def finish():
        return mars.finish_still_rgb(src, GAINS, M, EXPOSURE, lut, 255)

    for _ in range(2):
        x = native()
        np.testing.assert_array_equal(x, reference(src))
        rounded = (x + .5).astype(np.uint8)
        np.testing.assert_array_equal(rounded, finish())
        del x
    # Folding removes intermediate clipping and highlight protection.
    folded = (M * GAINS * EXPOSURE).T
    approx = np.clip(src @ folded, 0, 255)
    delta = np.abs((approx + .5).astype(np.int16) - rounded)
    changed = int(np.count_nonzero(delta.any(axis=2)))
    maximum = int(delta.max())
    del rounded, delta, approx
    funcs = [native, lambda: reference(src), finish]
    samples = [[], [], []]
    for i in range(runs):
        for j in range(3):
            k = (i+j) % 3
            start = perf_counter_ns()
            result = funcs[k]()
            samples[k].append((perf_counter_ns() - start) / 1e6)
            del result
    n = src.size // 3
    return dict(mars=metrics(samples[0], n), numpy=metrics(samples[1], n),
                finish_lut=metrics(samples[2], n), speedup=median(samples[1])/median(samples[0]),
                folded_changed_pixels=changed, folded_max_error=maximum,
                numpy_max_error=0, finish_max_error=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 0:
        parser.error("Expected runs >= 1 and threads >= 0")
    threads = mars.set_num_threads(args.threads)
    lib = Path(mars.info()["library_path"])
    if args.json and args.json.resolve() in {p.resolve() for p in [lib, *args.images]}:
        parser.error("Choose a separate report path")
    report = dict(numpy=np.__version__, library=fingerprint(lib), mars_threads=threads,
                  runs=args.runs, warmups=2, frames=[])
    for path in args.images:
        image = mars.imread(path)
        if image.channels != 3 or image.dtype != "uint8":
            parser.error("Expected RGB8")
        src = np.asarray(image).astype(np.uint16)
        row = measure(src, args.runs)
        report["frames"].append(dict(input=fingerprint(path), shape=image.shape, **row))
        print(path.name, row, flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
