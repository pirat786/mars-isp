"""Warm native vs NumPy tilt and cyclic seam comparisons on 512x512 crops."""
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


def luma(x):
    return ((x.astype(np.uint32) @ np.array([77, 150, 29], np.uint32) + 128) >> 8).astype(float)


def angle_np(a, b):
    window = np.outer(np.hanning(96), np.hanning(96))
    points = []
    for y in (0, 138, 277, 416):
        for x in (0, 138, 277, 416):
            p, q = (luma(im[y:y+96, x:x+96]) for im in (a, b))
            u, v, gap = correlate((p-p.mean())*window, (q-q.mean())*window)
            if gap >= .055 and max(abs(u), abs(v)) < 96*.42:
                points.append([x, y, x+u, y+v])
    p = np.array(points)
    i, j = np.triu_indices(len(p), k=1)
    x, y, u, v = (p[i]-p[j]).T
    return float(np.median(np.degrees(np.arctan2(x*v-y*u, x*u+y*v))))


def correct_np(a, b):
    angle = np.deg2rad(angle_np(a, b))
    h, w = b.shape[:2]
    cy, cx = (h-1)/2, (w-1)/2
    y, x = np.ogrid[:h, :w]
    u = cx + (x-cx)*np.cos(angle) - (y-cy)*np.sin(angle)
    v = cy + (x-cx)*np.sin(angle) + (y-cy)*np.cos(angle)
    valid = (u >= 0) & (v >= 0) & (u <= w-1) & (v <= h-1)
    i = np.clip(np.floor(u).astype(int), 0, w-2)
    j = np.clip(np.floor(v).astype(int), 0, h-2)
    fx, fy = (u-i)[..., None], (v-j)[..., None]
    top = b[j, i]*(1-fx) + b[j, i+1]*fx
    bottom = b[j+1, i]*(1-fx) + b[j+1, i+1]*fx
    return np.where(valid[..., None], np.rint(top*(1-fy)+bottom*fy), 0).astype("B")


def close_np(strip):
    h, w, _ = strip.shape
    head, tail = luma(strip[:, :64]), luma(strip[:, -64:])
    best = -2
    for overlap in range(32, 65):
        for dy in range(-4, 5):
            n = h-abs(dy)
            step = int(np.ceil(np.sqrt(n*overlap / 4096)))
            p = head[max(0, -dy):max(0, -dy)+n:step, :overlap:step]
            q = tail[max(0, dy):max(0, dy)+n:step, -overlap::step]
            p, q = p-p.mean(), q-q.mean()
            score = (p*q).sum()/np.sqrt((p*p).sum()*(q*q).sum())
            if score > best:
                best, length, drift = score, overlap, dy
    period = w-length
    height = h-abs(drift)
    base = max(0, -drift)
    pos = base + drift*np.arange(1, period-length+1)/(period-length+1)
    y = np.arange(height)[:, None] + np.floor(pos).astype(int)
    x = np.arange(length, period)
    f = (pos % 1)[None, :, None]
    result = np.empty((height, period, 3), np.uint8)
    result[:, length:] = np.rint(strip[y, x]*(1-f)+strip[np.minimum(y+1, h-1), x]*f)
    ramp = (0.5-0.5*np.cos(np.linspace(0, np.pi, length)))[None, :, None]
    first = strip[base:base+height, :length]
    last = strip[base+drift:base+drift+height, period:]
    result[:, :length] = np.rint(first*ramp + last*(1-ramp))
    return result, dict(overlap=length, drift=drift, confidence=best)


def timed(funcs, runs):
    times = {key: [] for key in funcs}
    keys = list(funcs)
    for _ in range(runs):
        for key in keys:
            start = perf_counter_ns()
            funcs[key]()
            times[key].append((perf_counter_ns()-start)/1e6)
        keys.append(keys.pop(0))
    return {key: metrics(values, 512*512) for key, values in times.items()}


def measure(a, runs):
    checks = []
    for angle in (-2., -.75, .25, 1.25, 2.5):
        b = mars.rotate(a, angle)
        corrected, info = mars.stitch.correct_tilt(a, b)
        inside = np.s_[24:-24, 24:-24]
        before = mars.mse(a[inside], b[inside])
        after = mars.mse(a[inside], corrected[inside])
        other = angle_np(a, b)
        if abs(info["angle_deg"]-angle) > .1 or after >= before:
            raise ValueError(f"Tilt check failed for {angle}: {info}")
        checks.append(dict(target=angle, mars=info["angle_deg"], numpy=other, before=before, after=after))
    b = mars.rotate(a, 1.25)
    strip = np.concatenate([a, np.roll(a[:, :48], 3, axis=0)], axis=1)
    funcs = dict(angle=lambda: mars.stitch.estimate_rotation(a, b), numpy_angle=lambda: angle_np(a, b),
                 numpy_correct=lambda: correct_np(a, b),
                 correct=lambda: mars.stitch.correct_tilt(a, b),
                 close=lambda: mars.stitch.close_panorama(strip, min_overlap=32, max_overlap=64),
                 numpy_close=lambda: close_np(strip))
    corrected, _ = funcs["correct"]()
    delta = np.abs(corrected[2:-2, 2:-2].astype(float) - funcs["numpy_correct"]()[2:-2, 2:-2])
    correction_mae = float(delta.mean())
    if correction_mae > 1:
        raise ValueError(f"Tilt correction MAE {correction_mae}")
    print("Correction MAE", correction_mae)
    out, info = funcs["close"]()
    expected, ref = funcs["numpy_close"]()
    for r in (info, ref):
        if (r["overlap"], r["drift"]) != (48, 3):
            raise ValueError(f"Incorrect closure {r}")
    error = int(np.abs(out.astype(np.int16)-expected).max())
    if error > 1:
        raise ValueError(f"Closure differs by {error} levels")
    for f in funcs.values():
        f()
    stats = timed(funcs, runs)
    print(checks, info, error)
    print({k: round(v["median_ms"], 4) for k, v in stats.items()})
    return dict(angles=checks, correction_mae=correction_mae, seam=info, pixel_max_error=error, timings=stats)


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
