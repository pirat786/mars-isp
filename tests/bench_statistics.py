"""Time the public Image statistics API without NumPy or Pillow."""
import argparse
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

from bench_report import Report, SEED, add_reports

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--runs", type=int, default=21)
    add_reports(parser)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 0:
        parser.error("Expected runs >= 1 and threads >= 0")
    threads = mars.set_num_threads(args.threads)
    args.library = Path(mars.info()["library_path"])
    args.baseline = None
    report = Report("statistics", args)
    print(f"{threads} threads, median of {args.runs} runs in ms")
    for path in [None, *args.images]:
        if path is None:
            data = bytearray(random.Random(SEED).randbytes(1920 * 1080 * 2))
            image = mars.Image.from_buffer(data, 1920, 1080, dtype="uint16")
        else:
            image = mars.imread(path)
        w, h = image.width, image.height
        report.frame(path, w, h)
        mask = mars.Image.from_buffer(bytearray([0, 1]) * (w * h // 2) + bytearray(w * h % 2), w, h)
        for label, kwargs in [("all", {}), ("channels", {"per_channel": True}),
                              ("mask", {"mask": mask}), ("mean", {"fields": "mean"}),
                              ("float32 moments", {"fields": ("mean", "std")})]:
            if label == "mask" and w * h == 1:
                continue
            times = []
            src = mars.scale_clamp(image, hi=65535, dtype="float32", strict=True) if label == "float32 moments" else image
            qs = () if "fields" in kwargs else (1, 50, 99)
            for i in range(args.runs + 2):
                start = perf_counter_ns()
                row = src.statistics(percentiles=qs, **kwargs)
                elapsed = (perf_counter_ns() - start) / 1e6
                if i == 0:
                    reference = row
                elif row != reference:
                    raise ValueError("Statistics changed between runs")
                if i >= 2:
                    times.append(elapsed)
            print(path.name if path else "synthetic", src.dtype, label, f"{median(times):.3f}")
            report.record(label, times, "current", threads)
    report.save()


if __name__ == "__main__":
    main()
