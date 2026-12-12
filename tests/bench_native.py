"""Compare release libraries on identical frames. Requires only Python 3.10+."""
import argparse
import ctypes as ct
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from bench_report import Report, add_reports, SEED

P, N, F = ct.c_void_p, ct.c_size_t, ct.c_float
I, U = ct.c_int32, ct.c_uint32


def bind(lib, name, signature, result=ct.c_int):
    fn = getattr(lib, f"mars_isp_{name}_v1")
    fn.argtypes = signature
    fn.restype = result
    return fn


DECODE = ct.CFUNCTYPE(None, P, N, N, N, N, N, P)


def read_photo(lib, path):
    data = path.read_bytes()
    decoded = []

    @DECODE
    def receive(ptr, length, w, h, channels, size, context):
        if channels == 3 and size == 1 and length == 3 * w * h:
            decoded.append((w, h, ct.string_at(ptr, length)))

    if bind(lib, "decode_png", [P, N, DECODE, P])(data, len(data), receive, None) or not decoded:
        raise ValueError(f"{path} must be an RGB8 PNG")
    return decoded[0]


def photo_inputs(lib, w, h, rgb):
    """Prepare all derived inputs once, outside the timed section."""
    n = w * h
    convert = bind(lib, "convert", [P, P, N, N, N, N, I])
    planes = {(3, 1): rgb}
    for ch, mode in [(1, 3), (4, 2)]:
        out = ct.create_string_buffer(n * ch)
        if convert(rgb, out, w, h, 3, 1, mode):
            raise RuntimeError("pixel conversion failed")
        planes[ch, 1] = out.raw
    for ch in (1, 3, 4):
        # Replicating both bytes maps [0,255] to [0,65535] exactly.
        wide = bytearray(n * ch * 2)
        wide[0::2] = wide[1::2] = planes[ch, 1]
        planes[ch, 2] = (ct.c_uint16 * (n * ch)).from_buffer(wide)
    return planes, photo_raw10(lib, w, h, rgb)


def photo_raw10(lib, w, h, rgb):
    """Sample RGGB directly from RGB8 without allocating other image layouts."""
    n = w * h
    mosaic = bytearray(n)
    for y in range(h):
        row = rgb[3*y*w:3*(y+1)*w]
        c = y % 2
        mosaic[y*w:(y+1)*w:2] = row[c::6]
        mosaic[y*w+1:(y+1)*w:2] = row[4+c::6]
    raw = (ct.c_uint16 * n)()
    scale = bind(lib, "scale_clamp", [P, P, N, F, F, F, F, N, N])
    if scale(bytes(mosaic), raw, n, 1023/255, 0, 0, 1023, 1, 2):
        raise RuntimeError("RAW10 conversion failed")
    return raw


def cases(w, h, photo=None):
    n = w * h
    rng = random.Random(SEED)
    if photo is None:
        src = ct.create_string_buffer(rng.randbytes(8 * n))
        raw = (ct.c_uint16 * n).from_buffer_copy(src)
        for i in range(n):
            raw[i] &= 1023
        smooth = (ct.c_uint16 * n)()
        ct.memset(smooth, 2, 2 * n)
        planes = {(c, s): src for c in (1, 3, 4) for s in (1, 2)}
        base = "noise"
    else:
        planes, raw = photo
        src = planes[3, 1]
        smooth = (ct.c_uint16 * n).from_buffer_copy(raw)
        base = "rggb"
    gray = planes[1, 1]
    for _ in range(n // 1000):
        smooth[rng.randrange(n)] = 1023
    for label, frame in [(base, raw), ("hot", smooth)]:
        for name, size in [("dpc_u16", 2), ("dpc_u16_to_f32", 4)]:
            yield f"{name}/{label}", name, [P, P, N, N, F, F, F, P, P, N, P], (
                frame, None, w, h, 1023, 32, 0.1, None, None, 0, None), size*n
    yield "malvar", "demosaic_malvar", [P, P, N, N, N, N], (raw, None, w, h, 0, 2), 6*n
    yield "stats", "frame_stats", [P, N, N, N, N, F, P], (raw, w, h, 1, 2, 1023, None), 20
    gains = (F * 3)(1.6, 1, 1.9)
    matrix = (F * 9)(1, 0, 0, 0, 1, 0, 0, 0, 1)
    lut = ct.create_string_buffer(bytes(round(255*(i/65535)**0.45) for i in range(65536)))
    yield "finish/u16", "still_finish_u16", [P, P, N, N, P, P, I, F, F, F, P, P, N, N], (
        planes[3, 2], None, w, h, gains, matrix, 1, 1.2, 65535, 0.98, None, lut, 65536, 1), 3*n
    for scale in (1, 4):
        yield f"chroma/{scale}x", "denoise_chroma", [P, P, N, N, N, N], (
            src, None, w, h, scale, 1), 3*n
    yield "resize/half", "resize", [P, N, N, P, N, N, N, N, I], (
        src, w, h, None, w//2, h//2, 3, 1, 1), (w//2)*(h//2)*3
    yield "gaussian", "gaussian_blur", [P, P, U, U, U, F, U], (gray, None, w, h, 1, 1.5, 1), n
    for op, label in enumerate(["erode", "dilate"]):
        yield label, "morph", [P, P, U, U, U, I, U], (gray, None, w, h, 3, op, 1), n
    kernel = (F * 9)(0, -1, 0, -1, 5, -1, 0, -1, 0)
    lo, hi = (F * 4)(20, 30, 40, 50), (F * 4)(200, 210, 220, 230)
    for ch in (1, 3, 4):
        for size in (1, 2):
            yield f"median/u{size*8}x{ch}", "median_blur", [P, P, N, N, N, N, N], (
                planes[ch, size], None, w, h, ch, size, 3), n*ch*size
        yield f"filter/u8x{ch}", "filter2d", [P, P, N, N, N, N, P, N, N], (
            planes[ch, 1], None, w, h, ch, 1, kernel, 3, 3), n*ch
        yield f"range/u8x{ch}", "in_range", [P, P, N, N, N, P, P], (planes[ch, 1], None, n, ch, 1, lo, hi), n
    for size, data in [(1, gray), (2, raw), (2, planes[1, 2])]:
        bins = 1 << (size*8)
        label = "raw10" if data is raw else f"u{size*8}"
        yield f"hist/{label}", "histogram", [P, N, N, P, N], (data, n, size, None, bins), bins*4
    for size in (1, 2):
        mono = planes[1, size]
        other = raw
        mask = raw
        if photo is not None:
            mask = gray.translate(bytes(255 if v > 128 else 0 for v in range(256)))
            other = gray[::-1]
            if size == 2:
                flipped = bytearray(2 * n)
                flipped[0::2] = flipped[1::2] = other
                other = (ct.c_uint16 * n).from_buffer(flipped)
        tag = f"u{size*8}"
        yield f"absdiff/{tag}", "absdiff", [P, P, P, N, N], (mono, other, None, n, size), size*n
        yield f"weighted/{tag}", "add_weighted", [P, P, P, N, F, F, F, N], (
            mono, other, None, n, 0.75, 0.25, 1.5, size), size*n
        yield f"lut/{tag}", "apply_lut", [P, P, N, P, N, N, N], (mono, None, n, lut, 65536, size, 1), n
        yield f"otsu/{tag}", "threshold", [P, P, N, N, F, F, I, P], (
            mono, None, n, size, 0, 255, 5, None), size*n
        yield f"mask/{tag}", "copy_masked", [P, P, P, N, N, N], (
            planes[3, size], mask, None, n, 3, size), 3*size*n


def measure(libs, case, runs):
    label, name, signature, args, length = case
    calls = []
    has_counter = name.startswith("dpc_") or name == "threshold"
    for lib in libs:
        output = ct.create_string_buffer(length)
        params = list(args)
        params[params.index(None)] = output
        if has_counter:
            params[-1] = ct.pointer(F() if name == "threshold" else N())
        calls.append((bind(lib, name, signature), params, output))
    times = [[] for _ in calls]
    for r in range(runs + 2):
        for i in (range(len(calls)) if r % 2 else reversed(range(len(calls)))):
            fn, params, _ = calls[i]
            start = perf_counter_ns()
            code = fn(*params)
            elapsed = perf_counter_ns() - start
            if code:
                raise RuntimeError(f"{label} failed with {code}")
            if r >= 2:
                times[i].append(elapsed / 1e6)
        if r in (0, runs + 1) and len(calls) == 2:
            if calls[0][2].raw != calls[1][2].raw or (
                has_counter and calls[0][1][-1][0] != calls[1][1][-1][0]
            ):
                raise ValueError(f"{label} outputs differ")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--image", type=Path, help="RGB8 PNG at native resolution")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--filter", default="")
    add_reports(parser)
    args = parser.parse_args()
    results = Report("native", args)
    if min(args.width, args.height) < 8 or args.runs < 1 or args.threads < 0:
        parser.error("minimum size 8x8, runs >= 1, threads >= 0")
    libs = [ct.CDLL(str(p.resolve())) for p in (args.baseline, args.library) if p]
    limits = {}
    for lib in libs:
        threads = bind(lib, "set_num_threads", [N], N)(args.threads)
        key = "current" if lib is libs[-1] else "baseline"
        limits[key] = threads
        caps = bind(lib, "simd_caps", [])()
        if results.enabled:
            results.builds[key]["simd_caps"] = caps
        print(lib._name, "threads", threads, "SIMD", caps)
    photo = None
    if args.image:
        args.width, args.height, rgb = read_photo(libs[-1], args.image)
        if min(args.width, args.height) < 8:
            parser.error("minimum image size is 8x8")
        print(args.image.name)
        photo = photo_inputs(libs[-1], args.width, args.height, rgb)
    print(f"{args.width}x{args.height}, median of {args.runs}, 2 warmups")
    if args.baseline:
        print("| Операция | Было, мс | Стало, мс | Ускорение | Изменение времени |")
        print("|:---|---:|---:|---:|---:|")
    else:
        print("| Операция | Медиана, мс | Мпикс/с |")
        print("|:---|---:|---:|")
    results.frame(args.image, args.width, args.height)
    for case in cases(args.width, args.height, photo):
        if args.filter not in case[0]:
            continue
        samples = measure(libs, case, args.runs)
        for key, values in zip(limits, samples):
            results.record(case[0], values, key, limits[key])
        times = list(map(median, samples))
        if args.baseline:
            before, after = times
            print(f"| {case[0]} | {before:.3f} | {after:.3f} | "
                  f"{before/after:.2f}x | {after/before-1:+.1%} |", flush=True)
        else:
            speed = args.width * args.height / times[0] / 1000
            print(f"| {case[0]} | {times[0]:.3f} | {speed:.1f} |", flush=True)
    results.save()


if __name__ == "__main__":
    main()
