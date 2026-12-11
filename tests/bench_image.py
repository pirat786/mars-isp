"""Compare ndarray and Image on identical frames. NumPy is only a benchmark dependency."""
import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import mars_isp as mars


def compare(name, old, new, rounds):
    for _ in range(2):
        before, after = old(), new()
    np.testing.assert_array_equal(before, np.asarray(after))
    samples = [[], []]
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            run = (old, new)[j]
            start = time.perf_counter_ns()
            result = run()
            samples[j].append((time.perf_counter_ns() - start) / 1e6)
            del result
    a, b = map(statistics.median, samples)
    print(f"| {name} | {a:.3f} | {b:.3f} | {a / b:.2f}x |", flush=True)


def bench(path, rounds):
    image = mars.imread(path)
    rgb = np.asarray(image)
    print(f"\n{path.name} {image.shape} {image.dtype}")
    print("| operation | ndarray ms | Image ms | speedup |")
    print("|---|---:|---:|---:|")
    compare("resize", lambda: mars.resize(rgb, 960, 540, strict=True),
            lambda: image.resize(960, 540), rounds)
    dst = mars.Image(960, 540, image.channels, image.dtype)
    other = np.empty(dst.shape, dtype=rgb.dtype)
    compare("resize out", lambda: mars.resize(rgb, 960, 540, out=other, strict=True),
            lambda: image.resize(960, 540, out=dst), rounds)
    # Synthesize RGGB outside the timer. These are rendered PNGs, not sensor captures.
    raw = np.empty(rgb.shape[:2], dtype=np.uint16)
    for y, x, channel in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
        plane = rgb[y::2, x::2, channel] if rgb.ndim == 3 else rgb[y::2, x::2]
        raw[y::2, x::2] = np.rint(plane.astype(np.float32) * (1023 / np.iinfo(rgb.dtype).max))
    source = mars.Image.from_buffer(raw, image.width, image.height, dtype="uint16")
    for raw_only in (True, False):
        pipe = mars.IspPipeline(raw_only=raw_only)
        first, second = mars.IspWorkspace(), mars.IspWorkspace()
        compare("raw_only" if raw_only else "ISP",
                lambda: pipe.run(raw, workspace=first),
                lambda: pipe.run(source, workspace=second), rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--rounds", default=21, type=int)
    args = parser.parse_args()
    print(f"{mars.get_num_threads()} threads, {args.rounds} paired samples")
    for photo in args.photos:
        bench(photo, args.rounds)
