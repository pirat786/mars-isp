"""Paired native vs NumPy RGB8 color benchmarks with numerical checks."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics
from color_reference import forward, inverse, distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def pairs(rgb):
    a = np.asarray(rgb)
    for space in ("xyz", "yuv", "lab"):
        encode = getattr(mars, "rgb_to_" + space)
        decode = getattr(mars, space + "_to_rgb")
        yield "rgb_to_" + space, lambda: encode(rgb), lambda: forward(a, space, np.float32)
        data = encode(rgb)
        view = np.asarray(data)
        yield space + "_to_rgb", lambda: decode(data), lambda: inverse(view, space, np.float32)
    other = data.roll(1, axis=1)
    second = np.asarray(other)
    yield "delta_e76", lambda: mars.delta_e76(data, other), lambda: distance(view, second)


def measure(name, native, reference, runs):
    error = 0.
    for _ in range(2):
        x, y = np.asarray(native()), reference()
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"{name}: shape or dtype mismatch")
        for i in range(0, len(x), 128):
            change = np.abs(x[i:i+128] - y[i:i+128]).max()
            if not np.isfinite(change) or change > (2e-4 if name == "rgb_to_lab" else 5e-5):
                raise ValueError(f"{name}: absolute error {change}")
            error = max(error, float(change))
        del x, y
    samples = [[], []]
    for i in range(runs):
        for j in (i % 2, 1 - i % 2):
            fn = (native, reference)[j]
            start = perf_counter_ns()
            result = fn()
            samples[j].append((perf_counter_ns() - start) / 1e6)
            del result
    return *samples, error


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
        rows = []
        report["frames"].append(dict(input=fingerprint(path), shape=image.shape, rows=rows))
        print(path.name, image.shape, "mars_ms numpy_ms speedup max_abs_error", flush=True)
        for name, native, reference in pairs(image):
            a, b, error = measure(name, native, reference, args.runs)
            n = image.width * image.height
            speedup = median(b) / median(a)
            rows.append(dict(operation=name, mars=metrics(a, n), numpy=metrics(b, n),
                             speedup=speedup, max_abs_error=error))
            print(name, f"{median(a):.3f} {median(b):.3f} {speedup:.2f} {error:.3g}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
