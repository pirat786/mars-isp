"""Warm 512x512 translation benchmarks and alignment stress cases."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics
from phase_reference import bilinear, correlate, shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def local(a, b, method):
    scores = mars.match_template(b[208:304, 208:304], a[224:288, 224:288], method, strict=True)
    index = scores.argmin() if method == "sad" else scores.argmax()
    y, x = np.unravel_index(index, scores.shape)
    return int(x)-16, int(y)-16


def measure(a, runs):
    b = np.roll(a, (-7, 11), axis=(0, 1))
    funcs = dict(mars=lambda: mars.phase_correlate(a, b),
                 numpy=lambda: correlate(a, b),
                 sad=lambda: local(a, b, "sad"), zncc=lambda: local(a, b, "zncc"))
    for _ in range(2):
        for fn in funcs.values():
            np.testing.assert_allclose(fn()[:2], (11, -7), atol=.001)
    times = {key: [] for key in funcs}
    order = list(funcs)
    for _ in range(runs):
        for key in order:
            start = perf_counter_ns()
            funcs[key]()
            times[key].append((perf_counter_ns()-start)/1e6)
        order.append(order.pop(0))
    stats = {k: metrics(v, a.size if k in ("mars", "numpy") else 96**2) for k, v in times.items()}
    print("ms", {k: round(v["median_ms"], 4) for k, v in stats.items()})
    return stats


def tilted(a, degrees):
    y, x = np.indices(a.shape)
    cy, cx = (np.array(a.shape)-1)/2
    t = np.radians(degrees)
    u = cx + (x-cx)*np.cos(t) + (y-cy)*np.sin(t)
    v = cy - (x-cx)*np.sin(t) + (y-cy)*np.cos(t)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u-i, v-j
    return sum(a[(j+dy) % a.shape[0], (i+dx) % a.shape[1]] * wx * wy
               for dx, wx in enumerate((1-fx, fx))
               for dy, wy in enumerate((1-fy, fy))).astype("f")


def accuracy(a):
    rng = np.random.default_rng(42)
    a = a.astype(np.float32)
    result = {}
    for case in ("periodic", "bilinear", "noise", "exposure", "black_edges", "tilt_0.5deg"):
        rows = []
        for dx, dy in [(3.2, -8.45), (-5.35, 7.12), (10.49, -1.51), (.25, .6), (-9.8, -6.3)]:
            b = bilinear(a, dx, dy) if case == "bilinear" else shift(a, dx, dy)
            if case == "tilt_0.5deg":
                b = tilted(b, .5)
            if case == "noise":
                b += rng.normal(0, 3, size=b.shape).astype("f")
            if case == "exposure":
                b = b*1.25 + 12
            if case == "black_edges":
                for axis, delta in enumerate((dy, dx)):
                    edge = int(np.ceil(abs(delta)))
                    strip = slice(0, edge) if delta > 0 else slice(-edge, None)
                    b.swapaxes(0, axis)[strip] = 0
            x, y, score = mars.phase_correlate(a, b, window=case == "black_edges")
            rows.append(dict(target=[dx, dy], measured=[x, y], confidence=score,
                             error=float(np.hypot(x-dx, y-dy))))
        errors = [r["error"] for r in rows]
        result[case] = dict(rows=rows, median=float(np.median(errors)), maximum=max(errors))
        print(case, "median/max px", result[case]["median"], max(errors))
        result[case]["rejected"] = sum(r["confidence"] < .15 for r in rows)
        result[case]["false_matches"] = sum(r["confidence"] >= .15 and r["error"] > 1 for r in rows)
        print("rejected/false", result[case]["rejected"], result[case]["false_matches"])
    scores = [mars.phase_correlate(a, rng.normal(128, 40, a.shape).astype("f"))[2] for _ in range(25)]
    result["unrelated"] = dict(trials=len(scores), false_matches=sum(v >= .15 for v in scores))
    print("unrelated", result["unrelated"])
    if max(result[k]["median"] for k in ("periodic", "bilinear")) > .1:
        raise ValueError("Median clean translation error exceeds 0.1 pixel")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--runs", type=int, default=21)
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
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 512:
            parser.error("Expected RGB8 of at least 512x512")
        y, x = rgb.shape[0]//2, rgb.shape[1]//2
        a = rgb[y-256:y+256, x-256:x+256, 1].copy()
        print(path.name)
        report["frames"].append(dict(input=fingerprint(path), timings=measure(a, args.runs),
                                     accuracy=accuracy(a)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
