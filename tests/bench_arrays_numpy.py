"""Paired RGB8 Image vs NumPy timings, including output allocation."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from bench_arrays import mars
from bench_report import fingerprint, metrics


def normalize(a):
    lo, hi = int(a.min()), int(a.max())
    if lo == hi:
        return np.zeros_like(a)
    if (lo, hi) == (0, 255):
        return a.copy()
    span = hi - lo
    table = np.clip(np.arange(256, dtype=np.int32) - lo, 0, span)
    return ((table * 255 + span // 2) // span).astype(np.uint8)[a]


def pairs(image):
    a = np.asarray(image)
    planes = mars.split_channels(image, strict=True)
    channels = tuple(map(np.asarray, planes))
    mask = mars.in_range(planes[0], 128, 255, strict=True)
    condition = np.asarray(mask).astype(bool)[..., None]
    xp, fp = (0, 64, 192, 255), (0, .1, .9, 1)
    yield "where", lambda: mars.where(mask, image, 0), lambda: np.where(condition, a, 0)
    yield "clip", lambda: image.clip(16, 235), lambda: np.clip(a, 16, 235)
    yield "normalize", image.normalize, lambda: normalize(a)
    yield "diff", lambda: image.diff(1), lambda: np.diff(a, axis=1)
    yield "cumsum", lambda: image.cumsum(1), lambda: np.cumsum(a, axis=1, dtype=np.uint64)
    yield "bincount", image.bincount, lambda: np.bincount(a.ravel()).astype(np.uint64)
    yield "interp", lambda: image.interp(xp, fp), lambda: np.interp(a, xp, fp).astype(np.float32)
    yield "interp LUT", lambda: image.interp(xp, fp), lambda: np.interp(np.arange(256), xp, fp).astype(np.float32)[a]
    yield "roll", lambda: image.roll(23, 1), lambda: np.roll(a, 23, axis=1)
    yield "stack", lambda: mars.stack(planes, -1), lambda: np.stack(channels, axis=-1)
    yield "concatenate", lambda: mars.concatenate((image, image), 1), lambda: np.concatenate((a, a), axis=1)
    yield "copy_contiguous", lambda: mars.copy_contiguous(image), lambda: a.copy(order="C")


def measure(native, reference, runs):
    for _ in range(2):
        a, b = np.asarray(native()), reference()
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise ValueError("Mismatched outputs")
        del a, b
    samples = [[], []]
    for i in range(runs):
        for j in (i % 2, 1 - i % 2):
            fn = (native, reference)[j]
            start = perf_counter_ns()
            result = fn()
            samples[j].append((perf_counter_ns() - start) / 1e6)
            del result
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 0:
        parser.error("Expected runs >= 1 and threads >= 0")
    threads = mars.set_num_threads(args.threads)
    lib = Path(mars.info()["library_path"])
    if args.json and args.json.resolve() in {p.resolve() for p in [lib, *args.images]}:
        parser.error("Choose a separate report path")
    report = dict(numpy=np.__version__, mars=mars.__version__, library=fingerprint(lib),
                  mars_threads=threads, runs=args.runs, warmups=2, frames=[])
    print(f"NumPy {np.__version__}, mars-isp {threads} threads, {args.runs} paired runs")
    for path in args.images:
        image = mars.imread(path)
        if image.channels != 3 or image.dtype != "uint8" or image.width < 2:
            parser.error("Expected RGB8 images at least two pixels wide")
        rows = []
        report["frames"].append(dict(input=fingerprint(path), shape=image.shape, rows=rows))
        print(f"\n{path.name} {image.shape}\n| Operation | mars ms | NumPy ms | NumPy / mars |")
        print("|---|---:|---:|---:|")
        for label, fn, ref in pairs(image):
            first, second = measure(fn, ref, args.runs)
            a, b = median(first), median(second)
            n = image.width * image.height
            rows.append(dict(operation=label, mars=metrics(first, n), numpy=metrics(second, n), speedup=b/a))
            print(f"| {label} | {a:.3f} | {b:.3f} | {b/a:.2f}x |", flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
