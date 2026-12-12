"""Additional photo benchmarks for the native ISP chain, CV, geometry and codecs."""
import argparse
import ctypes as ct
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench_report import Report, add_reports

from bench_native import DECODE, F, I, N, P, U, bind, measure, photo_inputs, read_photo

ENCODE = ct.CFUNCTYPE(None, P, N, P)
MATRIX = (F * 9)(1, 0, 0, 0, 1, 0, 0, 0, 1)


def check(code):
    if code:
        raise RuntimeError(f"Native call returned {code}")


def report(results, limits, label, times):
    for key, limit, values in zip(("baseline", "current"), limits, times):
        results.record(label, values, key, limit)
    old, new = map(median, times)
    print(f"| {label} | {old:.3f} | {new:.3f} | {old/new:.2f}x | {new/old-1:+.1%} |", flush=True)


def compare(results, limits, libs, runs, label, setup):
    # Each DLL has its own output. Reset mutable inputs outside the timer.
    calls = [setup(lib) for lib in libs]
    times = [[], []]
    for r in range(runs + 2):
        for i in ((0, 1) if r % 2 else (1, 0)):
            reset, call, _ = calls[i]
            reset()
            t = perf_counter_ns()
            call()
            elapsed = perf_counter_ns() - t
            if r >= 2:
                times[i].append(elapsed / 1e6)
        if r in (0, runs + 1) and calls[0][2]() != calls[1][2]():
            raise ValueError(f"{label} outputs differ")
    report(results, limits, label, times)
    return calls[0][2]()


def geometry(w, h, rgb, gray):
    n = w * h
    yield "clahe", "clahe", [P, P, N, N, N, N, F, N, N], (gray, None, w, h, 1, 1, 2, 8, 8), n
    yield "laplacian", "laplacian", [P, P, N, N, N, P], (gray, None, w, h, 1, None), 4*n
    yield "integral", "integral", [P, P, N, N, N], (gray, None, w, h, 1), 8*(w+1)*(h+1)
    yield "autocontrast", "autocontrast", [P, P, N, N, N, N, F, F], (
        rgb, None, w, h, 3, 1, 0, 0), 3*n
    yield "equalize", "equalize", [P, P, N, N, N, N], (rgb, None, w, h, 3, 1), 3*n
    for name, mode in [("rotate90", 1), ("convert", 0)]:
        yield name, name, [P, P, N, N, N, N, I], (rgb, None, w, h, 3, 1, mode), 3*n
    yield "resize/1080p", "resize", [P, N, N, P, N, N, N, N, I], (
        rgb, w, h, None, 1920, 1080, 3, 1, 1), 1920*1080*3
    radius = min(w, h) / 2
    yield "polar/4096x1400", "polar_unwrap", [P, N, N, P, N, N, F, F, F, F, F, F, N, N, I, ct.c_uint16], (
        rgb, w, h, None, 4096, 1400, w/2, h/2, radius/4, radius, 0, math.tau, 3, 1, 1, 0), 4096*1400*3
    mx = (F * w)(*(x + 0.5 for x in range(w)))
    xmap = bytes(mx) * h
    ymap = b"".join(bytes(F(y + 0.5)) * w for y in range(h))
    yield "remap", "remap", [P, N, N, P, N, N, P, P, N, N, I, I, ct.c_uint16], (
        rgb, w, h, None, w, h, xmap, ymap, 3, 1, 1, 0, 0), 3*n
    del xmap, ymap
    iw, ih = min(w, 1920), min(h, 1080)
    crop = b"".join(gray[y*w:y*w+iw] for y in range(ih))
    side = min(128, iw, ih)
    x, y = (iw-side)//2, (ih-side)//2
    template = b"".join(crop[r*iw+x:r*iw+x+side] for r in range(y, y+side))
    yield "match_template", "match_template", [P, N, N, P, N, N, N, N, P, I], (
        crop, iw, ih, template, side, side, 1, 1, None, 1), 4*(iw-side+1)*(ih-side+1)


def isp(lib, w, h, raw, stage):
    n = w * h
    corrected = ct.create_string_buffer(2*n)
    linear = ct.create_string_buffer(6*n)
    srgb = ct.create_string_buffer(3*n)
    out = ct.create_string_buffer(3*n)
    gains, lift = (F * 3)(1, 1, 1), F(1)
    lut = ct.create_string_buffer(1024)
    check(bind(lib, "srgb_lut", [P, N, F, F, N])(lut, 1024, 1, 0, 1))
    dpc = bind(lib, "dpc_u16", [P, P, N, N, F, F, F, P, P, N, P])
    dem = bind(lib, "demosaic_malvar", [P, P, N, N, N, N])
    wb = bind(lib, "auto_wb_lift_u16", [P, N, N, P, I, F, I, F, F, F, F, P, P])
    finish = bind(lib, "still_finish_u16", [P, P, N, N, P, P, I, F, F, F, P, P, N, N])
    post = bind(lib, "chroma_defringe", [P, P, N, N, N, P, F, P, N])

    def reset():
        gains[:] = [1, 1, 1]
        lift.value = 1

    def prepare():
        check(dpc(raw, corrected, w, h, 1023, 12, 0.30, None, None, 0, None))
        check(dem(corrected, linear, w, h, 0, 2))

    def balance():
        check(wb(linear, w, h, MATRIX, 1, 1023, 1, 0.32, 0.78, 0.22, 0.16, gains, ct.byref(lift)))

    def pipeline():
        prepare()
        balance()
        check(finish(linear, srgb, w, h, gains, MATRIX, 1, lift, 1023, 0.70, None, lut, 1024, 1))
        check(post(srgb, out, w, h, 4, None, 0.85, None, 1))

    if stage == "pipeline":
        return reset, pipeline, lambda: out.raw
    prepare()
    if stage == "awb/u16":
        return reset, balance, lambda: (bytes(gains), bytes(lift))
    floats = ct.create_string_buffer(n * 12)
    check(bind(lib, "scale_clamp", [P, P, N, F, F, F, F, N, N])(
        linear, floats, 3*n, 1, 0, 0, 65535, 2, 4))
    if stage == "awb/f32":
        auto = bind(lib, "auto_wb_lift", [P, N, N, P, I, F, I, P, P])
        return reset, lambda: check(auto(floats, w, h, MATRIX, 1, 1023, 1, gains, ct.byref(lift))), (
            lambda: (bytes(gains), bytes(lift)))
    tone = bind(lib, "still_finish", [P, P, N, P, P, I, F, F, P, N, N])
    balance()
    return lambda: None, lambda: check(tone(floats, srgb, n, gains, MATRIX, 1, lift, 1023, lut, 1024, 1)), lambda: srgb.raw


def inplace(lib, name, data, w, h):
    buf = ct.create_string_buffer(len(data))
    if name == "defringe":
        fn = bind(lib, name, [P, N, N, F, N])
        args = (buf, w, h, 0.85, 1)
    else:
        fn = bind(lib, name, [P, N, N, F, F, N])
        args = (buf, w, h, 5, 1023, 2)
    return lambda: ct.memmove(buf, data, len(data)), lambda: check(fn(*args)), lambda: buf.raw


def codec(lib, name, src, w, h, level=1):
    chunks = []
    checksum = U()

    def save(ptr, length, *metadata):
        chunks.append(ct.string_at(ptr, length))

    if name.startswith("decode_"):
        fn = bind(lib, name, [P, N, DECODE, P])
        args = (src, len(src), DECODE(save), None)
    elif name == "encode_jpeg":
        fn = bind(lib, name, [P, I, I, I, I, I, ENCODE, P])
        args = (src, w, h, 85, 0, 0, ENCODE(save), None)
    elif name == "encode_png":
        fn = bind(lib, name, [P, N, N, N, I, ENCODE, P])
        args = (src, w, h, 1, level, ENCODE(save), None)
    else:
        fn = bind(lib, name, [P, N, N, I, U, P, ENCODE, P])
        args = (src, w, h, 1, 1, ct.byref(checksum), ENCODE(save), None)

    def result():
        if not chunks:
            raise RuntimeError("empty codec result")
        return b"".join(chunks), checksum.value

    return chunks.clear, lambda: check(fn(*args)), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--group", choices=["isp", "geometry", "codec", "all"], default="all")
    add_reports(parser)
    args = parser.parse_args()
    results = Report("photo", args)
    if args.runs < 1 or args.threads < 0:
        parser.error("runs >= 1 and threads >= 0 required")
    libs = [ct.CDLL(str(p.resolve())) for p in (args.baseline, args.library)]
    limits = [bind(lib, "set_num_threads", [N], N)(args.threads) for lib in libs]
    w, h, rgb = read_photo(libs[-1], args.image)
    results.frame(args.image, w, h)
    print(f"{args.image.name}, {w}x{h}, {args.threads} threads, {args.runs} runs")
    print("| Operation | Before, ms | After, ms | Speedup | Time delta |")
    print("|:---|---:|---:|---:|---:|")
    if args.group in ("all", "isp", "geometry"):
        planes, raw = photo_inputs(libs[-1], w, h, rgb)
        gray = planes[1, 1]
        del planes
    if args.group in ("all", "isp"):
        for stage in ("pipeline", "awb/u16", "awb/f32", "finish/f32"):
            compare(results, limits, libs, args.runs, stage, lambda lib: isp(lib, w, h, raw, stage))
        for name, data in [("black_level", bytes(raw)), ("defringe", rgb)]:
            compare(results, limits, libs, args.runs, name, lambda lib: inplace(lib, name, data, w, h))
    if args.group in ("all", "geometry"):
        for case in geometry(w, h, rgb, gray):
            report(results, limits, case[0], measure(libs, case, args.runs))
    if args.group in ("all", "codec"):
        bgr = ct.create_string_buffer(len(rgb))
        check(bind(libs[-1], "convert", [P, P, N, N, N, N, I])(rgb, bgr, w, h, 3, 1, 0))
        for name, data, level in [("encode_jpeg", rgb, 85), ("encode_png", rgb, 1),
                                  ("encode_png", rgb, 9), ("compress_strip_bgr", bgr, 1)]:
            encoded, _ = compare(results, limits, libs, args.runs, f"{name}/{level}",
                                 lambda lib: codec(lib, name, data, w, h, level))
            if name == "encode_jpeg":
                compare(results, limits, libs, args.runs, "decode_jpeg", lambda lib: codec(lib, "decode_jpeg", encoded, w, h))
        png = args.image.read_bytes()
        compare(results, limits, libs, args.runs, "decode_png", lambda lib: codec(lib, "decode_png", png, w, h))
    results.save()


if __name__ == "__main__":
    main()
