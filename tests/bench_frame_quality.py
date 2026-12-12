"""Quality screening on seven controlled variants of each source image."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from bench_report import fingerprint, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def variants(a):
    motion = np.mean([np.roll(a, i, 1) for i in range(-7, 8)], axis=0).astype("B")
    return dict(original=a, gaussian=mars.gaussian_blur(a, 2.), motion=motion,
                bright=np.clip(a.astype(int)+190, 0, 255).astype("B"),
                dark=a//12, duplicate=a.copy(), shifted=np.roll(a, 16, axis=1))


def numpy_quality(frames):
    rows = []
    for a in frames:
        rgb = a.astype(np.int32)
        y = (77*rgb[..., 0] + 150*rgb[..., 1] + 29*rgb[..., 2] + 128) >> 8
        padded = np.pad(y, 1, mode="edge")
        lap = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2]
               + padded[1:-1, 2:] - 4*y)
        inner = y[1:-1, 1:-1]
        rows.append(dict(focus=float(lap.var()), mean=float(np.float32(inner.mean())),
                         clipped_pct=float(np.float32(100*(inner >= 250).mean())),
                         dark_pct=float(100*(inner <= 5).mean())))
    good = [r["focus"] for r in rows if r["focus"] >= 20 and 15 <= r["mean"] <= 240
            and r["clipped_pct"] <= 10 and r["dark_pct"] <= 60]
    threshold = max(20, .15 * np.median(good)) if good else 20
    last = None
    for i, (a, row) in enumerate(zip(frames, rows)):
        reasons = []
        if row["focus"] < threshold:
            reasons.append("low_focus")
        if row["mean"] > 240 or row["clipped_pct"] > 10:
            reasons.append("overexposed")
        if row["mean"] < 15 or row["dark_pct"] > 60:
            reasons.append("underexposed")
        mae = None
        if last is not None:
            mae = float(np.abs(np.subtract(a, frames[last], dtype=np.int16)).mean())
            if mae == 0:
                reasons.append("duplicate")
        row.update(source_index=i, focus_threshold=threshold, reasons=reasons,
                   reference=last, mae=mae, accepted=not reasons)
        if not reasons:
            last = i
    return rows


def measure(crop, runs):
    inputs = variants(crop)
    frames = list(inputs.values())
    funcs = dict(mars=lambda: mars.stitch.frame_quality(frames), numpy=lambda: numpy_quality(frames))
    native, reference = funcs["mars"](), funcs["numpy"]()
    errors = {}
    for a, b in zip(native, reference):
        for key in b:
            if isinstance(b[key], float):
                errors[key] = max(errors.get(key, 0), abs(a[key]-b[key]))
                np.testing.assert_allclose(a[key], b[key], atol=1e-8, rtol=1e-7)
            elif a[key] != b[key]:
                raise ValueError(f"{key} mismatch: {a} versus {b}")
    times = {key: [] for key in funcs}
    keys = list(funcs)
    for _ in range(runs):
        for key in keys:
            start = perf_counter_ns()
            funcs[key]()
            times[key].append((perf_counter_ns()-start)/1e6)
        keys.reverse()
    stats = {k: metrics(v, len(frames)*crop.shape[0]*crop.shape[1]) for k, v in times.items()}
    print({k: r["reasons"] for k, r in zip(inputs, native)})
    print(errors, {k: round(v["median_ms"], 4) for k, v in stats.items()})
    return dict(results=dict(zip(inputs, native)), max_errors=errors, timings=stats)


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
                or min(rgb.shape[:2]) < 512):
            parser.error("Expected textured RGB8 of at least 512x512")
        print(path.name)
        y, x = rgb.shape[0]//2, rgb.shape[1]//2
        crop = rgb[y-256:y+256, x-256:x+256].copy()
        report["frames"].append(dict(input=fingerprint(path), **measure(crop, args.runs)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
