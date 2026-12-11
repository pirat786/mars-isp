"""Sweep ISP limits on native-size photos, verifying identical RGB output."""
import argparse
import ctypes as ct
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench_native import N, bind, photo_raw10, read_photo
from bench_photo import isp


def sweep(library, baseline, image, runs):
    w, h, rgb = read_photo(library, image)
    raw = photo_raw10(library, w, h, rgb)
    del rgb
    auto = bind(library, "set_num_threads", [N], N)(0)
    modes = [(str(n), library, n) for n in (1, 2, 4, 6, 8) if n <= auto]
    modes.append(("auto", library, 0))
    if baseline:
        modes.insert(0, ("previous auto", baseline, 0))
    # Reuse buffers. Rotate the first configuration to reduce ordering bias.
    jobs = {lib: isp(lib, w, h, raw, "pipeline") for lib in (library, baseline) if lib}
    setters = {lib: bind(lib, "set_num_threads", [N], N) for lib in jobs}
    samples = {label: [] for label, _, _ in modes}
    limits = {}
    reference = None
    for r in range(runs + 2):
        offset = r % len(modes)
        for label, lib, limit in modes[offset:] + modes[:offset]:
            limits[label] = setters[lib](limit)
            reset, call, output = jobs[lib]
            reset()
            start = perf_counter_ns()
            call()
            elapsed = perf_counter_ns() - start
            if r >= 2:
                samples[label].append(elapsed / 1e6)
            if r in (0, runs + 1):
                frame = output()
                if reference is None:
                    reference = frame
                elif frame != reference:
                    raise ValueError(f"{image.name}: output mismatch for {label}")
    print(f"\n{image.name} ({w}x{h}), median of {runs} runs\n")
    print("| Mode | Limit | ms | FPS | vs 1 thread |")
    print("|:---|---:|---:|---:|---:|")
    single = median(samples["1"])
    for label, times in samples.items():
        ms = median(times)
        print(f"| {label} | {limits[label]} | {ms:.3f} | {1000/ms:.2f} | {single/ms:.2f}x |", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--runs", type=int, default=11)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    library = ct.CDLL(str(args.library.resolve()))
    previous = ct.CDLL(str(args.baseline.resolve())) if args.baseline else None
    for image in args.images:
        sweep(library, previous, image, args.runs)


if __name__ == "__main__":
    main()
