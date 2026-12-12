"""Compare Rust, NumPy and optional Pillow on RGB8 pairs offset by one column."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics
import quality_reference as ref

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars

try:
    from PIL import Image, ImageChops, ImageStat, __version__ as pillow
except ImportError:
    pillow = None


def measure(name, a, b, runs):
    funcs = {"mars": lambda: getattr(mars, name)(a, b)}
    if name in ("mse", "psnr"):
        def convert(value):
            if name == "mse":
                return value
            return 10*math.log10(255**2/value) if value else math.inf
        funcs["numpy"] = lambda: convert(ref.mse(a, b))
        if pillow:
            x, y = Image.fromarray(a), Image.fromarray(b)
            funcs["pillow"] = lambda: convert(sum(ImageStat.Stat(ImageChops.difference(x, y)).sum2)/a.size)
    elif name == "ssim":
        funcs["numpy"] = lambda: ref.ssim(a, b, 255)
    else:
        funcs["numpy"] = lambda: ref.seam(a, b)

    def values(x):
        return np.array(list(x.values()) if isinstance(x, dict) else [x])

    expected = values(funcs["numpy"]())
    samples = {k: [] for k in funcs}
    errors = {}
    for key, fn in funcs.items():
        result = values(fn())
        np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)
        errors[key] = float(np.max(np.abs(result-expected))) if np.isfinite(expected).all() else 0.
    keys = list(funcs)
    for _ in range(runs):
        for k in keys:
            start = perf_counter_ns()
            funcs[k]()
            samples[k].append((perf_counter_ns()-start)/1e6)
        keys.append(keys.pop(0))
    stats = {k: metrics(v, a.shape[0]*a.shape[1]) for k, v in samples.items()}
    print(name, a.shape, {k: round(v["median_ms"], 4) for k, v in stats.items()}, errors, flush=True)
    return dict(operation=name, shape=a.shape, timings=stats, max_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()
    lib = Path(mars.info()["library_path"])
    if args.json and args.json.resolve() in {p.resolve() for p in [lib, *args.images]}:
        parser.error("Choose a separate report path")
    if args.runs < 1 or args.threads < 0:
        parser.error("Invalid runs or threads")
    report = dict(numpy=np.__version__, pillow=pillow, runs=args.runs, library=fingerprint(lib),
                  threads=mars.set_num_threads(args.threads), frames=[])
    for path in args.images:
        a = np.asarray(mars.imread(path))
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
            parser.error("Expected RGB8")
        b = np.roll(a, 1, axis=1)
        rows = []
        print(path.name)
        for name in ("mse", "psnr", "ssim", "seam_metrics"):
            region = {"ssim": np.s_[:512, :512], "seam_metrics": np.s_[:140, :]}.get(name, np.s_[:])
            rows.append(measure(name, np.ascontiguousarray(a[region]),
                                np.ascontiguousarray(b[region]), args.runs))
        report["frames"].append(dict(input=fingerprint(path), rows=rows))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
