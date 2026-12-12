"""Exercise the synchronous ISP on a repeating Bayer10 sequence without NumPy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns

from bench_memory import rss
from bench_report import fingerprint, metrics, SEED


def frames(mars, width, height):
    rng = random.Random(SEED)
    mask = bytes(i & 3 for i in range(256))
    high = int(sys.byteorder == "little")
    for _ in range(4):
        data = bytearray(rng.randbytes(2 * width * height))
        data[high::2] = data[high::2].translate(mask)
        yield mars.Image.from_buffer(data, width, height, dtype="uint16")


def digest(image):
    return hashlib.sha256(image.buffer).hexdigest()


def run(mars, args):
    cfg = mars.Config()
    cfg.runtime.threads = args.threads
    cfg.isp.do_neutralize_clipped = True
    cfg.isp.hflip = cfg.isp.vflip = True
    inputs = list(frames(mars, args.width, args.height))
    raw_hashes = list(map(digest, inputs))
    # Compare every output to a full-frame path without workspace or strip fusion.
    expected = [digest(cfg.run(raw, fuse_demosaic=False, inplace_post=False)) for raw in inputs]
    cfg.runtime.reuse_buffers = True
    samples = [0.0] * args.frames
    checkpoints = []
    output = None
    for i in range(-args.warmup, args.frames):
        index = i % len(inputs)
        start = perf_counter_ns()
        result = cfg.run(inputs[index])
        elapsed = (perf_counter_ns() - start) / 1e6
        if digest(result) != expected[index]:
            raise RuntimeError(f"Different RGB output at frame {i}")
        if output is not None and result is not output:
            raise RuntimeError(f"Output buffer replaced at frame {i}")
        output = result
        if i >= 0:
            samples[i] = elapsed
        if i == -1 or i + 1 == args.frames or (i >= 0 and (i + 1) % args.interval == 0):
            current, peak = rss()
            checkpoints.append(dict(frame=i + 1, rss=current, peak=peak,
                                    retained=cfg.workspace.buffer_bytes()))
    if raw_hashes != list(map(digest, inputs)):
        raise RuntimeError("Input buffer modified")
    if any(c["retained"] != checkpoints[0]["retained"] for c in checkpoints):
        raise RuntimeError("Retained buffer sizes changed")
    del output, result
    cfg.workspace.reset()
    if any(cfg.workspace.buffer_bytes().values()):
        raise RuntimeError("Workspace reset failed")
    return dict(width=args.width, height=args.height, frames=args.frames, warmup=args.warmup,
                seed=SEED, threads=args.threads, input_sha256=raw_hashes, output_sha256=expected,
                checkpoints=checkpoints, peak_rss=checkpoints[-1]["peak"],
                rss_delta=checkpoints[-1]["rss"] - checkpoints[0]["rss"],
                max_ms=max(samples), over_33ms=sum(t > 1000 / 30 for t in samples),
                **metrics(samples, args.width * args.height))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--json", type=Path)
    for name, default in dict(width=1920, height=1080, frames=2000, threads=8,
                              warmup=40, interval=100).items():
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.width, args.height) < 16 or min(args.frames, args.threads, args.warmup, args.interval) < 1:
        parser.error("Expected dimensions >= 16 and positive counts")
    if args.json and args.json.resolve() == args.library.resolve():
        parser.error("Choose a separate report path")
    os.environ["MARS_ISP_LIBRARY"] = str(args.library.resolve())
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mars_isp as mars
    if not Path(mars.info()["library_path"]).samefile(args.library):
        raise RuntimeError("Unexpected native library")
    report = run(mars, args)
    report["library"] = fingerprint(args.library)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if isinstance(v, (int, float))})


if __name__ == "__main__":
    main()
