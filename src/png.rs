//! Fast parallel PNG encoder (RGB8, RGB16, Gray16) and incremental BGR strip compressor via flate2 (zlib-rs SIMD).
use core::ffi::{c_int, c_void};
use core::slice;
use flate2::{Compress, Compression, FlushCompress, Status};

pub type PngVisitor = unsafe extern "C" fn(*const u8, usize, *mut c_void);

#[inline]
fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[inline]
fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

#[inline]
fn adler32_combine(a1: u32, a2: u32, len2: usize) -> u32 {
    const BASE: u64 = 65521;
    let rem = (len2 as u64) % BASE;
    let mut s1 = u64::from(a1 & 0xFFFF);
    let mut s2 = (rem * s1) % BASE;
    s1 += u64::from(a2 & 0xFFFF) + BASE - 1;
    s2 += u64::from((a1 >> 16) & 0xFFFF) + u64::from((a2 >> 16) & 0xFFFF) + BASE - rem;
    s1 %= BASE;
    s2 %= BASE;
    ((s2 as u32) << 16) | (s1 as u32)
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[crc_start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

fn compress_raw_strip(strip: &[u8], level: u32, finish: bool) -> Option<(Vec<u8>, u32, usize)> {
    let mut comp = Compress::new(Compression::new(level), false);
    // Reserve worst-case bound for raw deflate + flush block
    let max_out = strip.len() + (strip.len() / 16384 + 2) * 16 + 64;
    let mut out = vec![0u8; max_out];
    let flush = if finish { FlushCompress::Finish } else { FlushCompress::Full };
    let mut in_off = 0usize;
    let mut out_off = 0usize;

    loop {
        if out_off == out.len() {
            out.resize(out.len() + 4096, 0);
        }
        let prev_in = comp.total_in();
        let prev_out = comp.total_out();
        let status = comp.compress(&strip[in_off..], &mut out[out_off..], flush).ok()?;
        in_off += (comp.total_in() - prev_in) as usize;
        out_off += (comp.total_out() - prev_out) as usize;
        match status {
            Status::StreamEnd => break,
            Status::Ok => {
                if !finish && in_off == strip.len() && out_off < out.len() {
                    break;
                }
            }
            Status::BufError => {
                if !finish && in_off == strip.len() && out_off < out.len() {
                    break;
                }
                out.resize(out.len() + 4096, 0);
            }
        }
    }
    out.truncate(out_off);
    Some((out, adler32(strip), strip.len()))
}

fn compress_parallel_raw(
    src: &[u8],
    level: u32,
    rows: usize,
    scan_stride: usize,
    finish_last: bool,
    adler_init: u32,
) -> Option<(Vec<u8>, u32)> {
    let threads = crate::parallel_threads(rows, src.len(), 131_072);
    let rows_per = rows.div_ceil(threads);
    let strip_bytes = rows_per * scan_stride;
    let chunks: Vec<&[u8]> = src.chunks(strip_bytes).collect();
    let n = chunks.len();

    let results: Vec<Option<(Vec<u8>, u32, usize)>> = if n <= 1 {
        vec![compress_raw_strip(src, level, finish_last)]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let is_last = finish_last && (i + 1 == n);
                    scope.spawn(move || compress_raw_strip(c, level, is_last))
                })
                .collect();
            handles.into_iter().map(|h| h.join().ok().flatten()).collect()
        })
    };

    if !results.iter().all(Option::is_some) {
        return None;
    }
    let total: usize = results.iter().flatten().map(|r| r.0.len()).sum();
    let mut out = Vec::with_capacity(total);
    let mut adler = adler_init;
    for item in results.into_iter().flatten() {
        out.extend_from_slice(&item.0);
        adler = adler32_combine(adler, item.1, item.2);
    }
    Some((out, adler))
}

fn compress_zlib_parallel(src: &[u8], level: c_int, rows: usize, scan_stride: usize) -> Option<Vec<u8>> {
    let z_level = level.clamp(0, 9) as u32;
    let (body, adler) = compress_parallel_raw(src, z_level, rows, scan_stride, true, 1)?;
    let mut out = Vec::with_capacity(2 + body.len() + 4);
    out.push(0x78);
    out.push(0x01);
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler.to_be_bytes());
    Some(out)
}

fn filter_rows_sub_u8(src: &[u8], raw_scanlines: &mut [u8], width: usize, height: usize) {
    let src_stride = width * 3;
    let dst_stride = 1 + src_stride;
    crate::parallel_zip_rows(src, raw_scanlines, src_stride, dst_stride, height, width * height, 65_536, |_, sc, dc| {
        for (sr, dr) in sc.chunks_exact(src_stride).zip(dc.chunks_exact_mut(dst_stride)) {
            dr[0] = 1; // Sub filter
            let out = &mut dr[1..];
            out[..3].copy_from_slice(&sr[..3]);
            for i in 3..src_stride {
                out[i] = sr[i].wrapping_sub(sr[i - 3]);
            }
        }
    });
}

fn filter_rows_sub_bgr_to_rgb(src: &[u8], raw_scanlines: &mut [u8], width: usize, height: usize) {
    let src_stride = width * 3;
    let dst_stride = 1 + src_stride;
    crate::parallel_zip_rows(src, raw_scanlines, src_stride, dst_stride, height, width * height, 65_536, |_, sc, dc| {
        for (sr, dr) in sc.chunks_exact(src_stride).zip(dc.chunks_exact_mut(dst_stride)) {
            dr[0] = 1; // Sub filter
            let out = &mut dr[1..];
            out[0] = sr[2];
            out[1] = sr[1];
            out[2] = sr[0];
            for x in (3..src_stride).step_by(3) {
                out[x] = sr[x + 2].wrapping_sub(sr[x - 1]);
                out[x + 1] = sr[x + 1].wrapping_sub(sr[x - 2]);
                out[x + 2] = sr[x].wrapping_sub(sr[x - 3]);
            }
        }
    });
}

fn filter_rows_sub_u16(src: &[u16], raw_scanlines: &mut [u8], width: usize, height: usize) {
    let src_stride = width * 3;
    let row_bytes = src_stride * 2;
    let dst_stride = 1 + row_bytes;
    crate::parallel_zip_rows(src, raw_scanlines, src_stride, dst_stride, height, width * height, 65_536, |_, sc, dc| {
        for (sr, dr) in sc.chunks_exact(src_stride).zip(dc.chunks_exact_mut(dst_stride)) {
            dr[0] = 1; // Sub filter
            let out = &mut dr[1..];
            for (x, &v) in sr.iter().enumerate() {
                let be = v.to_be_bytes();
                out[x * 2] = be[0];
                out[x * 2 + 1] = be[1];
            }
            for i in (6..row_bytes).rev() {
                out[i] = out[i].wrapping_sub(out[i - 6]);
            }
        }
    });
}

fn filter_rows_none_gray_u16(src: &[u16], raw_scanlines: &mut [u8], width: usize, height: usize) {
    let src_stride = width;
    let dst_stride = 1 + width * 2;
    crate::parallel_zip_rows(src, raw_scanlines, src_stride, dst_stride, height, width * height, 65_536, |_, sc, dc| {
        for (sr, dr) in sc.chunks_exact(src_stride).zip(dc.chunks_exact_mut(dst_stride)) {
            dr[0] = 0; // None filter
            let out = &mut dr[1..];
            for (x, &v) in sr.iter().enumerate() {
                let be = v.to_be_bytes();
                out[x * 2] = be[0];
                out[x * 2 + 1] = be[1];
            }
        }
    });
}

/// Encode contiguous RGB8 (`sample_bytes == 1`) or RGB16 (`sample_bytes == 2`) to PNG.
///
/// # Safety
/// `rgb` must be valid and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_png_v1(
    rgb: *const u8,
    width: usize,
    height: usize,
    sample_bytes: usize,
    level: c_int,
    visitor: Option<PngVisitor>,
    context: *mut c_void,
) -> i32 {
    if rgb.is_null() || visitor.is_none() || width == 0 || height == 0 || width > u32::MAX as usize || height > u32::MAX as usize {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let Some(row_bytes) = width.checked_mul(3).and_then(|v| v.checked_mul(sample_bytes)) else {
        return -1;
    };
    let Some(scan_len) = row_bytes.checked_add(1).and_then(|v| v.checked_mul(height)) else {
        return -1;
    };

    let mut raw_scanlines = vec![0u8; scan_len];
    let bit_depth: u8;
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let src = unsafe { slice::from_raw_parts(rgb, samples) };
            filter_rows_sub_u8(src, &mut raw_scanlines, width, height);
            bit_depth = 8;
        }
        2 if samples <= isize::MAX as usize / core::mem::size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let src = unsafe { slice::from_raw_parts(rgb.cast::<u16>(), samples) };
            filter_rows_sub_u16(src, &mut raw_scanlines, width, height);
            bit_depth = 16;
        }
        _ => return -1,
    }

    let Some(compressed) = compress_zlib_parallel(&raw_scanlines, level, height, row_bytes + 1) else {
        return -2;
    };

    let mut png = Vec::with_capacity(8 + 25 + 12 + compressed.len() + 12);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = 2; // RGB
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &compressed);
    push_chunk(&mut png, b"IEND", &[]);

    if let Some(cb) = visitor {
        unsafe { cb(png.as_ptr(), png.len(), context) };
    }
    0
}

/// Encode contiguous 16-bit grayscale (RAW Bayer) to 16-bit grayscale PNG.
///
/// # Safety
/// `raw` must be valid and aligned for `width * height` u16 elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_png16_gray_v1(
    raw: *const u16,
    width: usize,
    height: usize,
    level: c_int,
    visitor: Option<PngVisitor>,
    context: *mut c_void,
) -> i32 {
    if raw.is_null()
        || visitor.is_none()
        || width == 0
        || height == 0
        || width > u32::MAX as usize
        || height > u32::MAX as usize
        || !raw.is_aligned()
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels > isize::MAX as usize / core::mem::size_of::<u16>() {
        return -1;
    }
    let Some(row_bytes) = width.checked_mul(2) else {
        return -1;
    };
    let Some(scan_len) = row_bytes.checked_add(1).and_then(|v| v.checked_mul(height)) else {
        return -1;
    };

    let src = unsafe { slice::from_raw_parts(raw, pixels) };
    let mut raw_scanlines = vec![0u8; scan_len];
    filter_rows_none_gray_u16(src, &mut raw_scanlines, width, height);

    let Some(compressed) = compress_zlib_parallel(&raw_scanlines, level, height, row_bytes + 1) else {
        return -2;
    };

    let mut png = Vec::with_capacity(8 + 25 + 12 + compressed.len() + 12);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16; // bit depth
    ihdr[9] = 0;  // grayscale
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &compressed);
    push_chunk(&mut png, b"IEND", &[]);

    if let Some(cb) = visitor {
        unsafe { cb(png.as_ptr(), png.len(), context) };
    }
    0
}

/// Fused BGR8->RGB8 + PNG Sub filter + parallel raw deflate (Z_FULL_FLUSH) for IncrementalPng.
///
/// # Safety
/// `bgr` must be valid for `width * height * 3` bytes, and `adler_out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_compress_strip_bgr_v1(
    bgr: *const u8,
    width: usize,
    height: usize,
    level: c_int,
    adler_in: u32,
    adler_out: *mut u32,
    visitor: Option<PngVisitor>,
    context: *mut c_void,
) -> i32 {
    if bgr.is_null() || adler_out.is_null() || visitor.is_none() || width == 0 || height == 0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let Some(row_bytes) = width.checked_mul(3) else {
        return -1;
    };
    let Some(scan_len) = row_bytes.checked_add(1).and_then(|v| v.checked_mul(height)) else {
        return -1;
    };
    if samples > isize::MAX as usize {
        return -1;
    }

    let src = unsafe { slice::from_raw_parts(bgr, samples) };
    let mut raw_scanlines = vec![0u8; scan_len];
    filter_rows_sub_bgr_to_rgb(src, &mut raw_scanlines, width, height);

    let z_level = level.clamp(0, 9) as u32;
    let Some((compressed, new_adler)) = compress_parallel_raw(&raw_scanlines, z_level, height, row_bytes + 1, false, adler_in) else {
        return -2;
    };

    unsafe {
        *adler_out = new_adler;
        if let Some(cb) = visitor {
            cb(compressed.as_ptr(), compressed.len(), context);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn collect_cb(ptr: *const u8, len: usize, ctx: *mut c_void) {
        let out = unsafe { &mut *ctx.cast::<Vec<u8>>() };
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, len) });
    }

    #[test]
    fn encode_png_u8_u16_gray16_and_strip_bgr() {
        let img8 = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut out8: Vec<u8> = Vec::new();
        let rc8 = unsafe {
            mars_isp_encode_png_v1(
                img8.as_ptr(), 2, 2, 1, 1, Some(collect_cb), (&raw mut out8).cast(),
            )
        };
        assert_eq!(rc8, 0);
        assert_eq!(&out8[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&out8[12..16], b"IHDR");
        assert_eq!(&out8[out8.len() - 8..out8.len() - 4], b"IEND");

        let img16 = vec![1000u16, 2000, 3000, 4000, 5000, 6000];
        let mut out16: Vec<u8> = Vec::new();
        let rc16 = unsafe {
            mars_isp_encode_png_v1(
                img16.as_ptr().cast::<u8>(), 2, 1, 2, 1, Some(collect_cb), (&raw mut out16).cast(),
            )
        };
        assert_eq!(rc16, 0);
        assert_eq!(out16[24], 16);

        let gray16 = vec![100u16, 500, 1000, 65000];
        let mut out_g16: Vec<u8> = Vec::new();
        let rc_g16 = unsafe {
            mars_isp_encode_png16_gray_v1(
                gray16.as_ptr(), 2, 2, 3, Some(collect_cb), (&raw mut out_g16).cast(),
            )
        };
        assert_eq!(rc_g16, 0);
        assert_eq!(&out_g16[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(out_g16[24], 16);
        assert_eq!(out_g16[25], 0); // grayscale

        let bgr = vec![30u8, 20, 10, 60, 50, 40, 90, 80, 70, 120, 110, 100];
        let mut out_strip: Vec<u8> = Vec::new();
        let mut adler_out: u32 = 0;
        let rc_strip = unsafe {
            mars_isp_compress_strip_bgr_v1(
                bgr.as_ptr(), 2, 2, 1, 1, &raw mut adler_out, Some(collect_cb), (&raw mut out_strip).cast(),
            )
        };
        assert_eq!(rc_strip, 0);
        assert!(!out_strip.is_empty());
        assert_ne!(adler_out, 1);
    }
}
