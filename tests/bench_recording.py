"""Replay a recorded Bayer series, without touching camera settings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from bench_report import fingerprint, metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as m


def replay(manifest):
    cfg = json.loads(manifest.read_text(encoding="utf8"))
    w, h = cfg["width"], cfg["height"]
    white, pattern = cfg["white_level"], cfg["pattern"]
    packing = cfg["packing"]
    if min(w, h) < 16 or not 1 <= white <= 65535 or len(cfg["frames"]) < 2:
        raise ValueError("expected at least two Bayer frames of at least 16x16")
    report = dict(manifest=fingerprint(manifest), sensor=cfg["sensor"], packing=packing,
                  shape=[h, w], pattern=pattern, white_level=white, inputs=[], frames=[])

    def read(name):
        path = manifest.parent / name
        data = path.read_bytes()
        report["inputs"].append(dict(name=path.name, sha256=hashlib.sha256(data).hexdigest()))
        if packing == "u16le":
            stride = cfg.get("stride", 2*w)
            if stride < 2*w or len(data) < (h-1)*stride + 2*w:
                raise ValueError(f"short or invalid RAW frame: {name}")
            return np.ndarray((h,w), "<u2", buffer=data, strides=(stride,2)).astype(np.uint16)
        return m.unpack_raw(data, w, h, packing, stride=cfg.get("stride"), as_image=False)

    dark = read(cfg["dark"])
    bad = m.build_defect_map(dark, white_level=white)
    coords = tuple(bad.T) if len(bad) else None
    report["defect_count"] = len(bad)
    flat = read(cfg["flat"]) if cfg.get("flat") else None
    mesh = None
    if cfg.get("mesh") is not None:
        mesh = np.array(cfg["mesh"], dtype="f")
        if (mesh.ndim != 3 or mesh.shape[-1] != 4 or min(mesh.shape[:2]) < 2
                or not np.isfinite(mesh).all() or mesh.min() <= 0):
            raise ValueError("expected positive finite HxWx4 LSC gains")
        if flat is not None:
            raise ValueError("choose a flat or an LSC mesh to avoid double correction")

    def correct(raw):
        plane = m.calibrate_raw(raw, dark=dark, flat=flat, white_level=white, pattern=pattern)
        plane, fixed = m.correct_defect_pixels(plane, white, coords, keep_u16=True)
        if mesh is not None and m.lsc_mesh(plane, mesh) is None:
            raise ValueError("LSC correction failed")
        return plane, fixed

    if cfg.get("check_flat"):
        if cfg["check_flat"] == cfg.get("flat"):
            raise ValueError("use an independent flat for validation")
        test = read(cfg["check_flat"])
        corrected, _ = correct(test)
        def variation(plane):
            phases = [plane[y::2,x::2] for y in range(2) for x in range(2)]
            return [float(p.std()/p.mean()) if p.mean() else None for p in phases]
        report["flat_cv"] = dict(before=variation(test), after=variation(corrected))

    frames, times = [], []
    pipe = m.IspPipeline(raw_only=True, raw_steps=())
    for item in cfg["frames"]:
        raw = read(item["path"])
        start = perf_counter_ns()
        corrected, fixed = correct(raw)
        rgb = pipe.run(corrected, pattern=pattern, white_level=white)
        times.append((perf_counter_ns()-start)/1e6)
        frames.append(rgb)
        report["frames"].append(dict(fixed=fixed, stats=m.frame_stats(raw, white_level=white),
                                     exposure_us=item.get("exposure_us"), gain=item.get("gain")))
    report["processing"] = metrics(times, w*h)
    report["quality"] = m.stitch.frame_quality(frames)
    try:
        rows = m.stitch.align_pyramid(frames, axis=cfg.get("axis", "horizontal"))
    except ValueError as exc:
        report["alignment_error"] = str(exc)
    else:
        report["registration"] = rows
        for i, row in enumerate(rows):
            if "origin" in cfg["frames"][i]:
                x,y = cfg["frames"][i]["origin"]
                row["error_px"] = math.hypot(row["x"]-x, row["y"]-y)
            if i:
                try:
                    row["tilt"] = m.stitch.estimate_rotation(
                        frames[i-1], frames[i], dx=round(row["dx"]), dy=round(row["dy"]))
                except ValueError as exc:
                    row["tilt_error"] = str(exc)
    if cfg.get("bracket"):
        aligned = [correct(read(e["path"]))[0] for e in cfg["bracket"]]
        hdr = m.merge_hdr(aligned, [e["exposure_us"] for e in cfg["bracket"]], white_level=white)
        report["hdr"] = dict(min=float(hdr.min()), max=float(hdr.max()), finite=bool(np.isfinite(hdr).all()))
    if cfg.get("chart"):
        chart = cfg["chart"]
        report["ccm"] = m.fit_ccm(chart["measured"], chart["target"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(replay(args.manifest), ensure_ascii=False, allow_nan=False, indent=2)
    with args.json.open("x", encoding="utf8") as f:
        f.write(result + "\n")
