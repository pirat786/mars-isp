"""Compare configured Rust filters, full versus strip processing and NumPy."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import strip_reference as ref

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def legacy(lib, name, a, params):
    fn = getattr(lib, "mars_isp_" + name + "_v1")
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_float, ct.c_float, ct.c_size_t]
    if fn(a.ctypes.data, a.shape[1], a.shape[0], *params, a.itemsize):
        raise RuntimeError(name)
    return a


def measure(image, args, lib):
    im = mars.imread(image)
    h, w, ch = im.shape
    if min(w, h) < 512 or ch < 3:
        raise ValueError("Expected RGB at least 512 x 512")
    rgb = np.frombuffer(im.buffer, np.uint8).reshape(im.shape)
    rgb = rgb[(h-512)//2:(h-512)//2+512, (w-512)//2:(w-512)//2+512, :3].copy()
    raw = rgb[:, :, 1].astype(np.uint16)
    raw[::2, ::2] = rgb[::2, ::2, 0]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    raw *= 4
    rows = []
    for op, data, reference, params, options in [
        ("sharpen_y", rgb, ref.sharpen, (.25, 6.), dict(amount=.8, spike_thresh=0., radius=3, threshold=.02)),
        ("denoise_bayer", raw, ref.denoise, (1., 1023.), dict(radius=3)),
    ]:
        fn = getattr(mars, op)
        cases = {"default": fn, "full": lambda x: fn(x, **options),
                 "strip": lambda x: fn(x, tile_size=64, memory_limit_mb=1, **options),
                 "numpy": reference}
        if lib:
            cases["previous"] = lambda x: legacy(lib, op, x, params)
        outputs = {key: f(data.copy()) for key, f in cases.items()}
        if lib:
            np.testing.assert_array_equal(outputs["default"], outputs["previous"])
        np.testing.assert_array_equal(outputs["full"], outputs["strip"])
        err = np.abs(outputs["full"].astype(np.int32) - outputs["numpy"])
        samples = {key: [] for key in cases}
        keys = list(cases)
        for i in range(args.repeats):
            k = i % len(keys)
            for key in keys[k:] + keys[:k]:
                x = data.copy()
                start = perf_counter_ns()
                result = cases[key](x)
                samples[key].append((perf_counter_ns()-start)/1e6)
                del result
        times = {key: round(median(values), 4) for key, values in samples.items()}
        print(image.name, op, times, int(err.max()), round(float(err.mean()), 6))
        rows.append(dict(operation=op, median_ms=times, samples_ms=samples,
                         max_error=int(err.max()), mae=float(err.mean())))
    return dict(name=image.name, sha256=hashlib.sha256(image.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--previous", type=Path, help="Local trusted v1 build")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1 or args.json and args.json.resolve() in [
            p.resolve() for p in [*args.images, args.previous] if p]:
        parser.error("Use positive repeats and a separate output file")
    mars.set_num_threads(8)
    old = ct.CDLL(str(args.previous.resolve())) if args.previous else None
    if old:
        old.mars_isp_set_num_threads_v1(8)
    report = dict(threads=mars.get_num_threads(), numpy=np.__version__,
                  frames=[measure(p, args, old) for p in args.images])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")
