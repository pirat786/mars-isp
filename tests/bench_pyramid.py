"""Strip registration timings and cumulative translation errors on known crops."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics
from phase_reference import correlate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def strips(img, dx, dy):
    h, w = img.shape[:2]
    frames = []
    for i in range(12):
        x, y = dx*i + w//2 - 330, dy*i + h//2 - 80
        u, v = x % 1, y % 1
        patch = img[int(y):int(y)+161, int(x):int(x)+257].astype(float)
        row = patch[:, :-1]*(1-u) + patch[:, 1:]*u
        frames.append(np.rint(row[:-1]*(1-v) + row[1:]*v).astype("B"))
    return frames


def drift(img):
    cases = []
    for dx, dy in [(36.3, .3), (36.5, .25), (36.2, .4)]:
        frames = strips(img, dx, dy)
        target = np.arange(len(frames))[:, None] * [dx, dy]
        result = dict(step=[dx, dy])
        for name, flag in [("raw", False), ("corrected", True)]:
            rows = mars.stitch.align_pyramid(frames, correct_drift=flag)
            xy = np.array([(r["x"], r["y"]) for r in rows])
            result[name] = np.linalg.norm(xy-target, axis=1).tolist()
            if flag:
                result["links"] = sum(r["linked"] for r in rows)
        cases.append(result)
        print(dx, dy, result["links"], result["raw"][-1], result["corrected"][-1])
    return cases


def measure(image, runs):
    frames = strips(image[..., 1], 40, 0)
    pairs = list(zip(frames, frames[1:]))

    def native(**kw):
        report = mars.stitch.align_pyramid(frames, **kw)
        return [(r["dx"], r["dy"]) for r in report[1:]]

    def numpy_phase():
        return [(-x, -y) for x, y, _ in (correlate(a, b) for a, b in pairs)]

    funcs = dict(pyramid=native, numpy_phase=numpy_phase,
                 zncc=lambda: native(phase_threshold=1), sad=lambda: native(phase_threshold=1, fallback="sad"))
    funcs["no_links"] = lambda: native(correct_drift=False)
    times = {key: [] for key in funcs}
    method = [r["method"] for r in mars.stitch.align_pyramid(frames)[1:]]
    for key, fn in funcs.items():
        error = np.max(np.abs(np.asarray(fn()) - [40, 0]))
        if error >= .5:
            raise ValueError(f"{key} missed integer shift by {error}")
    keys = list(funcs)
    for _ in range(runs):
        for key in keys:
            start = perf_counter_ns()
            funcs[key]()
            times[key].append((perf_counter_ns()-start)/1e6)
        keys.append(keys.pop(0))
    stats = {k: metrics(v, len(frames)*frames[0].size) for k, v in times.items()}
    print(method, {k: round(v["median_ms"], 4) for k, v in stats.items()})
    return dict(method=method, timings=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    lib = Path(mars.info()["library_path"])
    if args.json and args.json.resolve() in {p.resolve() for p in [lib, *args.images]}:
        parser.error("Choose a separate report path")
    if args.runs < 1 or args.threads < 0:
        parser.error("Invalid runs or threads")
    report = dict(numpy=np.__version__, library=fingerprint(lib), runs=args.runs,
                  threads=mars.set_num_threads(args.threads), frames=[])
    for path in args.images:
        rgb = np.asarray(mars.imread(path))
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.shape[0] < 180 or rgb.shape[1] < 736):
            parser.error("Expected textured RGB8 of at least 736x180")
        print(path.name)
        report["frames"].append(dict(input=fingerprint(path), drift=drift(rgb), **measure(rgb, args.runs)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
