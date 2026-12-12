"""Time public array calls with packed Image inputs and newly allocated outputs."""
import argparse
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

from bench_report import Report, SEED, add_reports

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def cases(image):
    a, b, c = mars.split_channels(image, strict=True)
    mask = mars.in_range(a, 128, 255, strict=True)
    yield "where", lambda: mars.where(mask, image, 0)
    yield "clip", lambda: image.clip(16, 235)
    yield "normalize", image.normalize
    yield "diff x", lambda: image.diff(1)
    yield "cumsum x", lambda: image.cumsum(1)
    yield "bincount", image.bincount
    yield "interp", lambda: image.interp((0, 64, 192, 255), (0, .1, .9, 1))
    yield "roll x", lambda: image.roll(23, 1)
    yield "stack RGB", lambda: mars.stack((a, b, c), -1)
    yield "concatenate RGB", lambda: mars.concatenate((image, image), 1)
    yield "copy_contiguous", lambda: mars.copy_contiguous(image)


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
    report = Report("arrays", args)
    for path in [None, *args.images]:
        if path is None:
            data = bytearray(random.Random(SEED).randbytes(1920 * 1080 * 3))
            image = mars.Image.from_buffer(data, 1920, 1080, 3)
        else:
            image = mars.imread(path)
        if image.channels != 3 or image.dtype != "uint8" or image.width < 2:
            parser.error("Expected RGB8 images at least two pixels wide")
        report.frame(path, image.width, image.height)
        print(path.name if path else "synthetic", image.shape, flush=True)
        for label, fn in cases(image):
            samples = []
            for i in range(args.runs + 2):
                start = perf_counter_ns()
                result = fn()
                elapsed = (perf_counter_ns() - start) / 1e6
                del result
                if i >= 2:
                    samples.append(elapsed)
            report.record(label, samples, "current", threads)
            print(f"{label} {median(samples):.3f} ms", flush=True)
    report.save()


if __name__ == "__main__":
    main()
