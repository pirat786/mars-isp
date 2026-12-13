"""Compare public in-memory RGB codec calls on the same crop, with size and fidelity."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from PIL import Image, __version__ as pillow_version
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
    rgb = np.asarray(mars.imread(args.image))
    h, w = 480, 640
    y, x = (rgb.shape[0]-h)//2, (rgb.shape[1]-w)//2
    if min(y, x) < 0 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        parser.error("Expected an RGB8 image at least 640x480")
    a = rgb[y:y+h, x:x+w].copy()
    pil = Image.fromarray(a)
    results = dict(source=fingerprint(args.image), library=fingerprint(library), pillow=pillow_version,
                   numpy=np.__version__, width=w, height=h, threads=mars.set_num_threads(8), formats={})

    def timed(fn):
        for _ in range(2):
            fn()
        times = []
        for _ in range(args.runs):
            start = perf_counter_ns()
            fn()
            times.append((perf_counter_ns()-start)/1e6)
        return metrics(times, h*w)

    for fmt in ("png", "jpeg", "tiff", "bigtiff", "webp", "ppm", "bmp"):
        options = {"jpeg": dict(quality=90, subsampling=2), "webp": dict(lossless=True),
                   "png": dict(compress_level=1), "bigtiff": dict(big_tiff=True)}.get(fmt, {})

        def pil_encode():
            f = BytesIO()
            pil.save(f, "TIFF" if fmt == "bigtiff" else fmt.upper(), **options)
            return f.getvalue()

        def pil_decode():
            with Image.open(BytesIO(data)) as decoded:
                return np.array(decoded)

        def encode():
            return mars.imencode(a, fmt, **({"quality": 90} if fmt == "jpeg" else {}))

        data = encode()
        other = pil_encode()
        if fmt == "bigtiff" and mars.image_info(other)["format"] != "bigtiff":
            raise RuntimeError("Pillow version lacks BigTIFF writing")
        row = dict(mars_bytes=len(data), pillow_bytes=len(other),
                   mars_encode=timed(encode), pillow_encode=timed(pil_encode),
                   mars_decode=timed(lambda: mars.imdecode(data)), pillow_decode=timed(pil_decode))
        for name, encoded in (("mars", data), ("pillow", other)):
            with Image.open(BytesIO(encoded)) as decoded:
                error = np.asarray(decoded).astype(float) - a
            mse = float(np.mean(error**2))
            if fmt != "jpeg" and mse:
                raise RuntimeError(f"Unexpected {fmt} mismatch")
            row[name + "_psnr_db"] = None if not mse else float(10*np.log10(255**2/mse))
        print(fmt, len(data), len(other), [round(row[k]["median_ms"], 3)
              for k in ("mars_encode", "pillow_encode", "mars_decode", "pillow_decode")], flush=True)
        results["formats"][fmt] = row
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
