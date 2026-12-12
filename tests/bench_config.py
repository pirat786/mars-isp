"""Profile overhead on a reproducible 10-bit RGGB mosaic and flat u8 arrays."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def benchmark(path, repeats):
    src = mars.imread(path)
    h, w, ch = src.shape
    rgb = np.frombuffer(src.buffer, np.uint8).reshape(src.shape)
    rgb = rgb[(h-512)//2:(h-512)//2+512, (w-512)//2:(w-512)//2+512, :3].copy()
    if rgb.shape != (512, 512, 3):
        raise ValueError("Expected RGB at least 512 x 512")
    raw = rgb[:, :, 1].astype(np.uint16)
    raw[::2, ::2] = rgb[::2, ::2, 0]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    raw *= 4
    profiles = {key: mars.Config(key) for key in ("balanced", "fast", "quality")}
    a, b = rgb, rgb[::-1].copy()
    ops = {"pipeline": mars.IspPipeline().run, **{k: v.run for k, v in profiles.items()},
           "numpy_absdiff": lambda _: np.abs(a.astype(np.int16)-b).astype(np.uint8),
           "configured_absdiff": lambda _: profiles["balanced"].call("absdiff", a, b)}
    out = {k: fn(raw.copy()) for k, fn in ops.items()}
    np.testing.assert_array_equal(out["pipeline"], out["balanced"])
    np.testing.assert_array_equal(out["numpy_absdiff"], out["configured_absdiff"])
    times = {key: [] for key in ops}
    keys = list(ops)
    for i in range(repeats):
        offset = i % len(keys)
        for key in keys[offset:] + keys[:offset]:
            frame = raw.copy()
            start = perf_counter_ns()
            result = ops[key](frame)
            times[key].append((perf_counter_ns()-start)/1e6)
            del result
    return dict(image=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                median_ms={k: round(median(v), 4) for k, v in times.items()}, samples_ms=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1 or args.json and args.json.resolve() in [p.resolve() for p in args.images]:
        parser.error("Use positive repeats and a separate output file")
    mars.set_num_threads(8)
    report = dict(threads=mars.get_num_threads(), numpy=np.__version__,
                  frames=[benchmark(path, args.repeats) for path in args.images])
    for frame in report["frames"]:
        print(frame["image"], frame["median_ms"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")
