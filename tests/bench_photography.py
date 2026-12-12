"""P5 benchmarks on synthetic exposure brackets derived from a local RGB image."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from bench_report import fingerprint, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--runs", type=int, default=21)
    args = parser.parse_args()
    library = Path(mars.info()["library_path"])
    if args.runs < 1 or args.json and args.json.resolve() in (library.resolve(), args.image.resolve()):
        parser.error("Choose positive runs and a separate output file")
    h, w = 1080, 1920
    img = np.asarray(mars.imread(args.image))
    if img.shape[0] < h or img.shape[1] < w:
        parser.error("Expected a 1920x1080 or larger RGB image")
    rgb = (img[:h, :w, :3].astype(np.float32) / 255)**2.2
    del img
    rows = {}
    report = dict(library=fingerprint(library), image=fingerprint(args.image),
                  numpy=np.__version__, width=w, height=h, threads=mars.set_num_threads(8), rows=rows)

    def bench(name, fn, size=h*w, batch=1):
        for _ in range(3):
            fn()
        samples = []
        for _ in range(args.runs):
            start = perf_counter_ns()
            for _ in range(batch):
                fn()
            samples.append((perf_counter_ns() - start) / (batch * 1e6))
        rows[name] = metrics(samples, size)
        print(name, round(rows[name]["median_ms"], 4), round(rows[name]["p95_ms"], 4), flush=True)

    rng = np.random.default_rng(42)
    src = rng.random((24, 3))
    target = src @ np.array([[1.1, -.1, 0], [0, 1, 0], [0, -.2, 1.2]])
    bench("fit_ccm", lambda: mars.fit_ccm(src, target), 24, 100)
    bench("lstsq_numpy", lambda: np.linalg.lstsq(src, target, rcond=None)[0].T, 24, 100)
    low = rng.uniform(5, 15, (h, w)).astype(np.float32)
    high = low + 20
    bench("temperature_profile", lambda: mars.temperature_profile([(10, low), (30, high)], 15))
    bench("profile_numpy", lambda: low * .75 + high * .25)
    bench("correct_chromatic", lambda: mars.correct_chromatic(rgb, red=(.2, 0, 1.003),
                                                              blue=(-.4, .3, .998)))
    raw = (rgb[:, :, 1] * 1023).astype(np.int32)
    frames = [np.clip(raw + rng.integers(-10, 11, (h, w)), 0, 1023).astype(np.uint16) for _ in range(3)]
    bench("temporal_raw", lambda: mars.temporal_raw(frames))

    def numpy_temporal():
        a = np.stack(frames).astype(np.int32)
        ok = np.abs(a - a[-1]) <= 12
        return np.floor((a * ok).sum(axis=0) / ok.sum(axis=0) + .5).astype(np.uint16)

    np.testing.assert_array_equal(mars.temporal_raw(frames), numpy_temporal())
    bench("temporal_numpy", numpy_temporal)
    times = [.25, 1, 4]
    bracket = [np.minimum(rgb * (t * 2), 1) for t in times]
    bench("merge_hdr", lambda: mars.merge_hdr(bracket, times))
    bench("exposure_fusion", lambda: mars.exposure_fusion(bracket, times))
    radiance = mars.merge_hdr(bracket, times)
    bench("local_tone_map", lambda: mars.local_tone_map(radiance))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
