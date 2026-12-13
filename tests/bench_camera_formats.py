"""Camera payload conversion, including the public API and RGB8 allocation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

from bench_report import fingerprint, metrics, SEED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--runs", type=int, default=21)
    args = parser.parse_args()
    library = Path(mars.info()["library_path"])
    if args.runs < 1 or args.json and args.json.resolve() == library.resolve():
        parser.error("Choose positive runs and a separate output file")
    w, h = 1920, 1080
    rng = random.Random(SEED)
    data = bytearray(rng.randbytes(2*w*h))
    rgb = mars.decode_camera(data, w, h, "rgb565", as_image=True)
    jpeg = mars.imencode(rgb, "jpeg", quality=90)
    report = dict(width=w, height=h, threads=mars.set_num_threads(8), seed=SEED,
                  library=fingerprint(library), rows={})
    for fmt in ("nv12", "nv21", "i420", "yv12", "yuyv", "uyvy", "rgb565", "rgb565be", "mjpeg"):
        src = jpeg if fmt == "mjpeg" else data
        samples = []
        for i in range(-3, args.runs):
            start = perf_counter_ns()
            result = mars.decode_camera(src, w, h, fmt, as_image=True)
            elapsed = (perf_counter_ns()-start)/1e6
            if i >= 0:
                samples.append(elapsed)
            if i == -3:
                digest = hashlib.sha256(result.buffer).hexdigest()
            if i == args.runs-1 and digest != hashlib.sha256(result.buffer).hexdigest():
                raise RuntimeError(f"Unstable {fmt} output")
            del result
        stats = metrics(samples, w*h)
        report["rows"][fmt] = dict(sha256=digest, **stats)
        print(fmt, round(stats["median_ms"], 3), round(stats["p95_ms"], 3))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
