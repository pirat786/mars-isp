"""ISP image buffer accounting and selection of native streaming kernels."""
from contextlib import contextmanager
from ctypes import c_float, c_uint32
from math import sqrt

from mars_isp._ffi import _isp_function, _native_lib, get_num_threads
from mars_isp.ops.color import _malvar_functions, _inplace_chroma, _packed_finish


def sample_step(pixels, target):
    # Reproduce Rust f32 casts and rounding at perfect-square boundaries.
    target = max(1000, int(target))
    ratio = c_float(c_float(pixels).value / c_float(target).value).value
    return max(1, int(c_float(sqrt(ratio)).value))


def malvar_step(pipe, raw):
    if (not pipe.fuse_demosaic or not pipe.fuse_color or pipe.raw_only
            or pipe.linear_hook is not None or pipe.demosaic != "malvar5x5"
            or str(raw.dtype) != "uint16" or raw.ndim != 2
            or (pipe.do_neutralize_clipped and _packed_finish() is None)):
        return 0
    step = sample_step(raw.size, pipe.wb_target_samples)
    return step if step >= 2 and all(_malvar_functions()) else 0


MIB = 1 << 20


def _ceil(n, d):
    return (n + d - 1) // d


def inplace_pair(pipe, index, reuse):
    return (pipe.inplace_post and pipe.post_hook is None and not pipe.out16
            and pipe.defringe_strength > 0 and _inplace_chroma() is not None
            and not (reuse and "flip" in pipe.post_steps[index+2:]))


def _strip(width, height, rows, halo, bpp):
    # Mirrors raw::filter_strips. Also reserve the saved input halo.
    if not rows or rows >= height:
        return 12 * width * height
    return width * (min(height, rows + 2 * halo) * (12 + bpp) + min(halo, height) * bpp)


def _has_byte_dpc():
    return hasattr(_native_lib(), "mars_isp_dpc_u8_v1")


def _estimate(pipe, raw, white, reuse, threads, rows):
    """Conservative live image payloads. External inputs and allocator overhead are excluded."""
    h, w = map(int, raw.shape)
    pixels = w * h
    item = int(raw.itemsize)
    output_item = 2 if pipe.out16 else 1
    output = 3 * output_item * pixels
    copy = 0 if raw.flags.c_contiguous and raw.flags.aligned else pixels * item
    dpc = "dpc" in pipe.raw_steps
    corrected = pixels * item if dpc else 0
    if item == 1 and dpc and (pipe.raw_steps[-1] != "dpc" or white > 255.5
                              or pipe.black_level_pct > 0 or not _has_byte_dpc()):
        # Legacy float DPC and rint/clip conversion can overlap for RAW chains.
        corrected = pixels * 4
    bayer = max(copy, corrected)
    grid = malvar_step(pipe, raw)
    dem_item = 2 if item == 2 or (dpc and white > 255.5) else 1
    dem = 0 if grid else 3 * dem_item * pixels
    steps = tuple(pipe.post_steps)
    pair = not pipe.raw_only and any(
        steps[i:i+2] == ("chroma_nr", "defringe") for i in range(len(steps)))
    inplace = pair and all(inplace_pair(pipe, i, reuse)
                           for i, k in enumerate(steps) if k == "chroma_nr")
    separate = (not pipe.raw_only and any(
        k == "chroma_nr" and (not inplace or steps[i+1:i+2] != ("defringe",))
        for i, k in enumerate(steps)))
    separate |= "flip" in steps and (pipe.hflip or pipe.vflip)
    results = output * (2 if separate else 1)
    # A reusable workspace may already hold every requested buffer at entry.
    retained = corrected + dem + results if reuse else 0
    raw_base = retained + copy if reuse else bayer
    peak = {"raw": raw_base}
    if dpc:
        peak["dpc"] = raw_base + (12 * pixels if corrected == 4 * pixels else corrected)
    if "hotpix" in pipe.raw_steps:
        peak["hotpix"] = raw_base + 12 * pixels + 512
    if "bayer_nr" in pipe.raw_steps and pipe.bayer_nr_strength:
        peak["bayer_nr"] = raw_base + _strip(w, h, rows, 2 * pipe.bayer_nr_radius, item)
    if not grid:
        # RCD and AHD have 4 and 13 float planes per worker band, with four halo rows per side.
        planes = {"rcd": 4, "ahd": 13}.get(pipe.demosaic, 0)
        band_pixels = w * (h + 8 * min(threads, h))
        peak["demosaic"] = raw_base + (0 if reuse else dem) + 4 * planes * band_pixels
    lut = ((1 << (8 * dem_item)) if pipe.raw_only else max(2, round(white)+1)) * output_item
    linear = 0
    if not pipe.raw_only:
        step = sample_step(pixels, pipe.wb_target_samples)
        samples = _ceil(w, step) * _ceil(h, step)
        packed = pipe.fuse_color and _packed_finish() is not None
        if pipe.linear_hook or (not packed and (dem_item == 1 or pipe.do_neutralize_clipped)):
            linear = pixels * 12
        source = (raw_base if grid else retained if reuse else dem) + linear
        # Both median vectors, including possible capacity growth on extension.
        peak["awb"] = source + (6 * samples + 6 * w * threads if grid else 0) + 16 * samples + 512 + lut
    else:
        source = retained if reuse else dem
    scratch = 0
    if grid:
        scratch += 6 * w * min(h, max(1, min(16, 16384 // (3*w))))
    if not pipe.raw_only and (dem_item == 1 or pipe.do_neutralize_clipped):
        scratch += 12 * w
    peak["finish"] = source + lut + (0 if reuse else output) + threads * scratch

    post = (retained if reuse else results) + lut
    peak["output"] = post
    if not pipe.raw_only:
        sw = max(1, w // max(1, pipe.chroma_nr_strength))
        sh = max(1, h // max(1, pipe.chroma_nr_strength))
        nr = "chroma_nr" in steps
        if nr:
            peak["chroma_nr"] = post + 16 * sw * sh + 40 * w + threads * 16 * w
        if "defringe" in steps and pipe.defringe_strength > 0:
            # 5 padded float planes + shifts, 48 RGB rows, chroma row scratch,
            # and 8 source rows on each side of a band boundary.
            band_rows = min(512, max(64, _ceil(h, threads)))
            bands = _ceil(h, band_rows)
            worker = 4 * (5 * 48 + 32) * min(272, w) + 64 * 3 * w * output_item
            worker += 16 * w if pair else 0
            halos = 16 * (bands - 1) * 3 * w * output_item
            planes = 8 * sw * sh + 24 * w if pair else 0
            peak["defringe"] = post + planes + halos + min(threads, bands) * worker
        if "sharpen_y" in steps:
            peak["sharpen_y"] = post + _strip(w, h, rows, pipe.sharpen_radius, 3 * output_item)
    return peak


def memory_plan(pipe, raw, white, reuse):
    if raw.ndim != 2 or min(raw.shape) < 1 or str(raw.dtype) not in ("uint8", "uint16"):
        raise ValueError("Memory planning requires a nonempty uint8/uint16 Bayer plane")
    if type(pipe.memory_limit_mb) is not int or not 0 <= pipe.memory_limit_mb <= 1048576:
        raise ValueError("memory_limit_mb must be an integer in 0..1048576")
    if type(pipe.tile_size) is not int or not 0 <= pipe.tile_size <= 1048576:
        raise ValueError("tile_size must be an integer in 0..1048576")
    limit = pipe.memory_limit_mb * MIB
    maximum = get_num_threads()
    height = int(raw.shape[0])
    rows = min(pipe.tile_size or height, height)
    threads = maximum

    def estimate(t, r):
        return _estimate(pipe, raw, white, reuse, t, r)

    def fits(stages):
        return not limit or max(stages.values()) <= limit

    stages = estimate(threads, rows)
    if not fits(stages):
        # Reduce local scratch first, then the active workers. Leave full-frame
        # filters intact when even their smallest strip costs more than the frame.
        smallest = estimate(threads, 1)
        if max(smallest.values()) <= max(stages.values()):
            rows, stages = 1, smallest
        if not fits(stages) and _thread_swap() is not None:
            for t in range(min(maximum - 1, 1024), 0, -1):
                threads = t
                stages = estimate(t, rows)
                if fits(stages):
                    break
        if fits(stages):
            high = min(pipe.tile_size or height, height)
            if fits(estimate(threads, high)):
                rows = high
            else:
                while rows < high:
                    mid = (rows + high + 1) // 2
                    if fits(estimate(threads, mid)):
                        rows = mid
                    else:
                        high = mid - 1
            stages = estimate(threads, rows)
    return dict(limit_bytes=limit, peak_bytes=max(stages.values()), fits=fits(stages),
                peak_stage=max(stages, key=stages.get), stages=stages,
                threads=threads, tile_size=rows if rows < height else 0,
                malvar_step=malvar_step(pipe, raw), reuse_buffers=reuse)


def _thread_swap():
    return _isp_function("mars_isp_swap_thread_limit_v1", (c_uint32,))


@contextmanager
def planned_threads(count):
    if count == get_num_threads():
        yield
        return
    swap = _thread_swap()
    previous = swap(count)
    if previous < 0:
        raise ValueError("Invalid thread limit")
    try:
        yield
    finally:
        swap(previous)
