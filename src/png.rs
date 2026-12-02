//! Fast parallel PNG encoder (RGB8 and RGB16) with libz dynamic loading and pure-Rust DEFLATE fallback.
use core::ffi::{c_int, c_void};
use core::slice;

pub type PngVisitor = unsafe extern "C" fn(*const u8, usize, *mut c_void);

#[inline]
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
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

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[crc_start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

#[cfg(unix)]
mod sys_zlib {
    use super::*;
    use core::ffi::{c_char, c_uint, c_ulong};
    use core::mem::{size_of, transmute};
    use std::sync::OnceLock;

    const RTLD_LAZY: c_int = 1;
    const Z_DEFLATED: c_int = 8;
    const Z_DEFAULT_STRATEGY: c_int = 0;
    const Z_FULL_FLUSH: c_int = 3;
    const Z_FINISH: c_int = 4;
    const Z_OK: c_int = 0;
    const Z_STREAM_END: c_int = 1;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[repr(C)]
    struct ZStream {
        next_in: *const u8,
        avail_in: c_uint,
        total_in: c_ulong,
        next_out: *mut u8,
        avail_out: c_uint,
        total_out: c_ulong,
        msg: *const c_char,
        state: *mut c_void,
        zalloc: *mut c_void,
        zfree: *mut c_void,
        opaque: *mut c_void,
        data_type: c_int,
        adler: c_ulong,
        reserved: c_ulong,
    }

    type CompressBoundFn = unsafe extern "C" fn(c_ulong) -> c_ulong;
    type Compress2Fn = unsafe extern "C" fn(*mut u8, *mut c_ulong, *const u8, c_ulong, c_int) -> c_int;
    type ZlibVersionFn = unsafe extern "C" fn() -> *const c_char;
    type DeflateInit2Fn = unsafe extern "C" fn(*mut ZStream, c_int, c_int, c_int, c_int, c_int, *const c_char, c_int) -> c_int;
    type DeflateFn = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
    type DeflateEndFn = unsafe extern "C" fn(*mut ZStream) -> c_int;

    #[derive(Clone, Copy)]
    struct ZlibApi {
        compress_bound: CompressBoundFn,
        compress2: Compress2Fn,
        zlib_version: Option<ZlibVersionFn>,
        deflate_init2: Option<DeflateInit2Fn>,
        deflate: Option<DeflateFn>,
        deflate_end: Option<DeflateEndFn>,
    }
    unsafe impl Send for ZlibApi {}
    unsafe impl Sync for ZlibApi {}

    static ZLIB_API: OnceLock<Option<ZlibApi>> = OnceLock::new();

    fn load_zlib() -> Option<ZlibApi> {
        *ZLIB_API.get_or_init(|| unsafe {
            #[cfg(target_os = "macos")]
            let names = [b"libz.1.dylib\0".as_ptr(), b"libz.dylib\0".as_ptr()];
            #[cfg(not(target_os = "macos"))]
            let names = [b"libz.so.1\0".as_ptr(), b"libz.so\0".as_ptr()];
            let mut handle = core::ptr::null_mut();
            for name in names {
                handle = dlopen(name.cast(), RTLD_LAZY);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            let cb = dlsym(handle, b"compressBound\0".as_ptr().cast());
            let c2 = dlsym(handle, b"compress2\0".as_ptr().cast());
            if cb.is_null() || c2.is_null() {
                return None;
            }
            let zv = dlsym(handle, b"zlibVersion\0".as_ptr().cast());
            let di = dlsym(handle, b"deflateInit2_\0".as_ptr().cast());
            let df = dlsym(handle, b"deflate\0".as_ptr().cast());
            let de = dlsym(handle, b"deflateEnd\0".as_ptr().cast());
            Some(ZlibApi {
                compress_bound: transmute::<*mut c_void, CompressBoundFn>(cb),
                compress2: transmute::<*mut c_void, Compress2Fn>(c2),
                zlib_version: (!zv.is_null()).then(|| transmute::<*mut c_void, ZlibVersionFn>(zv)),
                deflate_init2: (!di.is_null()).then(|| transmute::<*mut c_void, DeflateInit2Fn>(di)),
                deflate: (!df.is_null()).then(|| transmute::<*mut c_void, DeflateFn>(df)),
                deflate_end: (!de.is_null()).then(|| transmute::<*mut c_void, DeflateEndFn>(de)),
            })
        })
    }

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

    fn compress_raw_strip(api: ZlibApi, strip: &[u8], level: c_int, last: bool) -> Option<(Vec<u8>, u32, usize)> {
        let ver_fn = api.zlib_version?;
        let init2 = api.deflate_init2?;
        let deflate_fn = api.deflate?;
        let end_fn = api.deflate_end?;
        unsafe {
            let ver = ver_fn();
            let mut strm: ZStream = core::mem::zeroed();
            if init2(
                &mut strm,
                level,
                Z_DEFLATED,
                -15,
                8,
                Z_DEFAULT_STRATEGY,
                ver,
                size_of::<ZStream>() as c_int,
            ) != Z_OK
            {
                return None;
            }
            let bound = (api.compress_bound)(strip.len() as c_ulong) as usize + 64;
            let mut out = vec![0u8; bound];
            strm.next_in = strip.as_ptr();
            strm.avail_in = strip.len() as c_uint;
            strm.next_out = out.as_mut_ptr();
            strm.avail_out = out.len() as c_uint;
            let flush = if last { Z_FINISH } else { Z_FULL_FLUSH };
            let rc = deflate_fn(&mut strm, flush);
            let produced = strm.total_out as usize;
            end_fn(&mut strm);
            let ok = if last { rc == Z_STREAM_END } else { rc == Z_OK && strm.avail_in == 0 };
            if !ok {
                return None;
            }
            out.truncate(produced);
            Some((out, adler32(strip), strip.len()))
        }
    }

    pub(super) fn compress_zlib(src: &[u8], level: c_int, rows: usize, scan_stride: usize) -> Option<Vec<u8>> {
        let api = load_zlib()?;
        let threads = crate::parallel_threads(rows, src.len(), 262_144);
        if threads > 1 && api.deflate_init2.is_some() && src.len() <= u32::MAX as usize {
            let rows_per = rows.div_ceil(threads);
            let strip_bytes = rows_per * scan_stride;
            let chunks: Vec<&[u8]> = src.chunks(strip_bytes).collect();
            let n = chunks.len();
            let results: Vec<Option<(Vec<u8>, u32, usize)>> = std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let is_last = i + 1 == n;
                        scope.spawn(move || compress_raw_strip(api, c, level, is_last))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().ok().flatten()).collect()
            });
            if results.iter().all(Option::is_some) {
                let total: usize = results.iter().flatten().map(|r| r.0.len()).sum();
                let mut out = Vec::with_capacity(2 + total + 4);
                out.push(0x78);
                out.push(0x01);
                let mut adler = 1u32;
                for item in results.into_iter().flatten() {
                    out.extend_from_slice(&item.0);
                    adler = adler32_combine(adler, item.1, item.2);
                }
                out.extend_from_slice(&adler.to_be_bytes());
                return Some(out);
            }
        }
        unsafe {
            let src_len = src.len() as c_ulong;
            let bound = (api.compress_bound)(src_len) as usize;
            let mut dst = vec![0u8; bound];
            let mut dst_len = bound as c_ulong;
            let rc = (api.compress2)(dst.as_mut_ptr(), &mut dst_len, src.as_ptr(), src_len, level);
            if rc != 0 {
                return None;
            }
            dst.truncate(dst_len as usize);
            Some(dst)
        }
    }
}

#[cfg(not(unix))]
mod sys_zlib {
    use super::*;
    pub(super) fn compress_zlib(_src: &[u8], _level: c_int, _rows: usize, _scan_stride: usize) -> Option<Vec<u8>> {
        None
    }
}

/// Pure-Rust zlib fallback using stored DEFLATE blocks (fast, valid zlib, used when libz is absent).
fn compress_zlib_stored(src: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65535;
    let blocks = src.len().div_ceil(MAX_BLOCK).max(1);
    let mut out = Vec::with_capacity(2 + src.len() + blocks * 5 + 4);
    out.push(0x78);
    out.push(0x01);
    if src.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut off = 0usize;
        while off < src.len() {
            let end = (off + MAX_BLOCK).min(src.len());
            let len = (end - off) as u16;
            let is_last = u8::from(end == src.len());
            out.push(is_last);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(&src[off..end]);
            off = end;
        }
    }
    out.extend_from_slice(&adler32(src).to_be_bytes());
    out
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

    let z_level = level.clamp(0, 9);
    let compressed = match sys_zlib::compress_zlib(&raw_scanlines, z_level, height, row_bytes + 1) {
        Some(c) => c,
        None if z_level == 0 => compress_zlib_stored(&raw_scanlines),
        None => return -2,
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

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn collect_cb(ptr: *const u8, len: usize, ctx: *mut c_void) {
        let out = unsafe { &mut *ctx.cast::<Vec<u8>>() };
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, len) });
    }

    #[test]
    fn encode_png_u8_and_u16_produce_valid_chunks() {
        let img8 = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut out8: Vec<u8> = Vec::new();
        let rc8 = unsafe {
            mars_isp_encode_png_v1(
                img8.as_ptr(), 2, 2, 1, 0, Some(collect_cb), (&raw mut out8).cast(),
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
                img16.as_ptr().cast::<u8>(), 2, 1, 2, 0, Some(collect_cb), (&raw mut out16).cast(),
            )
        };
        assert_eq!(rc16, 0);
        assert_eq!(&out16[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(out16[24], 16); // bit depth
    }
}
