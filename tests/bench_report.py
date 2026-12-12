"""Optional, dependency-free reports for the native benchmarks."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median

SEED = 42


def add_reports(parser):
    parser.add_argument("--json", type=Path, help="Write metadata and raw samples")
    parser.add_argument("--markdown", type=Path, help="Write summary tables")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"name": path.name, "sha256": digest.hexdigest()}


def metrics(times, pixels):
    ms = median(times)
    return dict(samples_ms=times, median_ms=ms,
                p95_ms=sorted(times)[math.ceil(len(times) * .95) - 1],
                fps=1000 / ms, mpix_s=pixels / (1000 * ms))


class Report:
    def __init__(self, suite, args):
        self.args = args
        self.frames = []
        self.suite = suite
        self.enabled = bool(args.json or args.markdown)
        if self.enabled:
            paths = [p.resolve() for p in (args.json, args.markdown) if p]
            inputs = [p.resolve() for p in (args.library, args.baseline,
                      getattr(args, "image", None), *getattr(args, "images", [])) if p]
            if len(set(paths)) != len(paths) or set(paths).intersection(inputs):
                raise ValueError("Report paths must be distinct from inputs and each other")
            self.builds = {key: fingerprint(path) for key, path in
                           (("baseline", args.baseline), ("current", args.library)) if path}

    def frame(self, image, width, height):
        if self.enabled:
            self.frames.append(dict(input=fingerprint(image) if image else {"name": "synthetic"},
                                    width=width, height=height, rows=[]))

    def record(self, operation, times, build, threads, mode=None):
        if self.enabled:
            frame = self.frames[-1]
            frame["rows"].append(dict(operation=operation, build=build, threads=threads,
                                      mode=mode, **metrics(times, frame["width"] * frame["height"])))

    def save(self):
        if not self.enabled:
            return
        args = self.args
        if args.json:
            data = dict(schema=1, suite=self.suite, platform=platform.platform(),
                        cpu=platform.processor(), architecture=platform.machine(),
                        cpus=os.cpu_count(), python=platform.python_version(), seed=SEED,
                        warmups=2, runs=args.runs, builds=self.builds, frames=self.frames,
                        requested_threads=getattr(args, "threads", None))
            args.json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        if args.markdown:
            lines = [f"# {self.suite} ({args.runs} runs, 2 warmups)", ""]
            for frame in self.frames:
                lines.extend([f"## {frame['input']['name']} ({frame['width']}×{frame['height']})", "",
                              "| Operation | Build | Mode | Threads | Median ms | p95 ms | FPS | MPix/s |",
                              "|---|---|---|---:|---:|---:|---:|---:|"])
                for row in frame["rows"]:
                    lines.append(f"| {row['operation']} | {row['build']} | {row['mode'] or '-'} | "
                                 f"{row['threads']} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} | "
                                 f"{row['fps']:.2f} | {row['mpix_s']:.2f} |")
                lines.append("")
            args.markdown.write_text("\n".join(lines), encoding="utf8")
