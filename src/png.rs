//! Fast parallel PNG encoder (RGB8, RGB16, Gray16) and incremental BGR strip compressor via flate2 (zlib-rs SIMD).
use core::ffi::{c_int, c_void};
use core::slice;
use flate2::{Compress, Compression, FlushCompress, Status};

pub type PngVisitor = unsafe extern "C" fn(*const u8, usize, *mut c_void);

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

fn write_chunk_parts<W: std::io::Write>(w: &mut W, tag: &[u8; 4], parts: &[&[u8]]) -> std::io::Result<()> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let len_u32 = u32::try_from(total).map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "PNG chunk too large"))?;
    w.write_all(&len_u32.to_be_bytes())?;
    w.write_all(tag)?;
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(tag);
    for p in parts {
        if !p.is_empty() {
            w.write_all(p)?;
            hasher.update(p);
        }
    }
    w.write_all(&hasher.finalize().to_be_bytes())
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    let _ = write_chunk_parts(out, tag, &[payload]);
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
        let slots: Vec<std::sync::Mutex<Option<(Vec<u8>, u32, usize)>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        crate::parallel_for(n, threads, |i| {
            let is_last = finish_last && (i + 1 == n);
            let res = compress_raw_strip(chunks[i], level, is_last);
            if let Ok(mut g) = slots[i].lock() {
                *g = res;
            }
        });
        slots.into_iter().map(|m| m.into_inner().ok().flatten()).collect()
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

fn zlib_header_for_level(z_level: u32) -> [u8; 2] {
    match z_level {
        0..=1 => [0x78, 0x01],
        2..=5 => [0x78, 0x5E],
        6 => [0x78, 0x9C],
        _ => [0x78, 0xDA],
    }
}

fn compress_zlib_parallel(src: &[u8], level: c_int, rows: usize, scan_stride: usize) -> Option<Vec<u8>> {
    let z_level = level.clamp(0, 9) as u32;
    let (body, adler) = compress_parallel_raw(src, z_level, rows, scan_stride, true, 1)?;
    let mut out = Vec::with_capacity(2 + body.len() + 4);
    out.extend_from_slice(&zlib_header_for_level(z_level));
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler.to_be_bytes());
    Some(out)
}

#[inline(always)]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn filter_row_adaptive_u8_ret(row: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8], cand: &mut [u8]) -> u8 {
    let n = row.len();
    let mut best_type = 0u8;
    let mut best_score: u64 = row.iter().map(|&b| (b as i8 as i32).unsigned_abs() as u64).sum();
    dst.copy_from_slice(row);

    {
        let mut score = 0u64;
        for i in 0..bpp.min(n) {
            let v = row[i];
            cand[i] = v;
            score += (v as i8 as i32).unsigned_abs() as u64;
        }
        for i in bpp..n {
            let v = row[i].wrapping_sub(row[i - bpp]);
            cand[i] = v;
            score += (v as i8 as i32).unsigned_abs() as u64;
        }
        if score < best_score {
            best_score = score;
            best_type = 1;
            dst.copy_from_slice(cand);
        }
    }

    if let Some(pr) = prev {
        {
            let mut score = 0u64;
            for i in 0..n {
                let v = row[i].wrapping_sub(pr[i]);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_score = score;
                best_type = 2;
                dst.copy_from_slice(cand);
            }
        }
        {
            let mut score = 0u64;
            for i in 0..bpp.min(n) {
                let avg = pr[i] >> 1;
                let v = row[i].wrapping_sub(avg);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            for i in bpp..n {
                let avg = ((u16::from(row[i - bpp]) + u16::from(pr[i])) >> 1) as u8;
                let v = row[i].wrapping_sub(avg);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_score = score;
                best_type = 3;
                dst.copy_from_slice(cand);
            }
        }
        {
            let mut score = 0u64;
            for i in 0..bpp.min(n) {
                let v = row[i].wrapping_sub(pr[i]);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            for i in bpp..n {
                let p = paeth_predictor(row[i - bpp], pr[i], pr[i - bpp]);
                let v = row[i].wrapping_sub(p);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_type = 4;
                dst.copy_from_slice(cand);
            }
        }
    }
    best_type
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

fn encode_png_to_writer<W: std::io::Write>(
    src_bytes: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    level: c_int,
    ppm_x: u32,
    ppm_y: u32,
    writer: &mut W,
) -> i32 {
    let color_type: u8 = match channels {
        1 => 0,
        3 => 2,
        4 => 6,
        _ => return -1,
    };
    let bit_depth: u8 = match sample_bytes {
        1 => 8,
        2 => 16,
        _ => return -1,
    };
    let bpp = channels * sample_bytes;
    let row_bytes = width * bpp;
    let scan_stride = row_bytes + 1;
    let z_level = level.clamp(0, 9) as u32;
    let adaptive = sample_bytes == 1 && z_level >= 6;

    let threads = crate::parallel_threads(height, width * height * bpp, 65_536);
    let rows_per = height.div_ceil(threads);
    let n_strips = height.div_ceil(rows_per);

    let slots: Vec<std::sync::Mutex<Option<(Vec<u8>, u32, usize)>>> =
        (0..n_strips).map(|_| std::sync::Mutex::new(None)).collect();

    crate::parallel_for(n_strips, threads, |s_idx| {
        let y0 = s_idx * rows_per;
        let y1 = (y0 + rows_per).min(height);
        let strip_h = y1 - y0;
        let mut strip_raw = vec![0u8; strip_h * scan_stride];

        if sample_bytes == 1 {
            if adaptive {
                let mut cand = vec![0u8; row_bytes];
                for ly in 0..strip_h {
                    let abs_y = y0 + ly;
                    let row = &src_bytes[abs_y * row_bytes..(abs_y + 1) * row_bytes];
                    let prev = if abs_y > 0 {
                        Some(&src_bytes[(abs_y - 1) * row_bytes..abs_y * row_bytes])
                    } else {
                        None
                    };
                    let dr = &mut strip_raw[ly * scan_stride..(ly + 1) * scan_stride];
                    dr[0] = filter_row_adaptive_u8_ret(row, prev, bpp, &mut dr[1..], &mut cand);
                }
            } else {
                for ly in 0..strip_h {
                    let abs_y = y0 + ly;
                    let row = &src_bytes[abs_y * row_bytes..(abs_y + 1) * row_bytes];
                    let dr = &mut strip_raw[ly * scan_stride..(ly + 1) * scan_stride];
                    dr[0] = 1;
                    let out = &mut dr[1..];
                    out[..bpp].copy_from_slice(&row[..bpp]);
                    for i in bpp..row_bytes {
                        out[i] = row[i].wrapping_sub(row[i - bpp]);
                    }
                }
            }
        } else {
            let row_elems = width * channels;
            for ly in 0..strip_h {
                let abs_y = y0 + ly;
                let row_b = &src_bytes[abs_y * row_bytes..(abs_y + 1) * row_bytes];
                let dr = &mut strip_raw[ly * scan_stride..(ly + 1) * scan_stride];
                dr[0] = 1;
                let out = &mut dr[1..];
                for x in 0..row_elems {
                    let v = u16::from_ne_bytes([row_b[x * 2], row_b[x * 2 + 1]]);
                    let be = v.to_be_bytes();
                    out[x * 2] = be[0];
                    out[x * 2 + 1] = be[1];
                }
                for i in (bpp..row_bytes).rev() {
                    out[i] = out[i].wrapping_sub(out[i - bpp]);
                }
            }
        }

        let is_last = s_idx + 1 == n_strips;
        let res = compress_raw_strip(&strip_raw, z_level, is_last);
        drop(strip_raw);
        if let Ok(mut g) = slots[s_idx].lock() {
            *g = res;
        }
    });

    let mut strips = Vec::with_capacity(n_strips);
    for m in slots {
        let Some(item) = m.into_inner().ok().flatten() else {
            return -2;
        };
        strips.push(item);
    }

    let mut adler = 1u32;
    for (_, a, len) in &strips {
        adler = adler32_combine(adler, *a, *len);
    }
    let zlib_hdr = zlib_header_for_level(z_level);
    let adler_be = adler.to_be_bytes();

    if writer.write_all(b"\x89PNG\r\n\x1a\n").is_err() {
        return -3;
    }
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    if write_chunk_parts(writer, b"IHDR", &[&ihdr]).is_err() {
        return -3;
    }
    if ppm_x > 0 && ppm_y > 0 {
        let mut phys = [0u8; 9];
        phys[0..4].copy_from_slice(&ppm_x.to_be_bytes());
        phys[4..8].copy_from_slice(&ppm_y.to_be_bytes());
        phys[8] = 1; // meter
        if write_chunk_parts(writer, b"pHYs", &[&phys]).is_err() {
            return -3;
        }
    }

    if strips.len() == 1 {
        if write_chunk_parts(writer, b"IDAT", &[&zlib_hdr, &strips[0].0, &adler_be]).is_err() {
            return -3;
        }
    } else {
        for (i, (body, _, _)) in strips.iter().enumerate() {
            let res = if i == 0 {
                write_chunk_parts(writer, b"IDAT", &[&zlib_hdr, body])
            } else if i + 1 == strips.len() {
                write_chunk_parts(writer, b"IDAT", &[body, &adler_be])
            } else {
                write_chunk_parts(writer, b"IDAT", &[body])
            };
            if res.is_err() {
                return -3;
            }
        }
    }
    if write_chunk_parts(writer, b"IEND", &[]).is_err() {
        return -3;
    }
    0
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
    unsafe { mars_isp_encode_png_v2(rgb, width, height, 3, sample_bytes, level, 0, 0, visitor, context) }
}

/// Encode contiguous Gray/RGB/RGBA (`channels` 1/3/4, `sample_bytes` 1/2) to PNG with optional pHYs DPI metadata.
///
/// # Safety
/// `src` must be valid and aligned for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_png_v2(
    src: *const u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    level: c_int,
    ppm_x: u32,
    ppm_y: u32,
    visitor: Option<PngVisitor>,
    context: *mut c_void,
) -> i32 {
    if src.is_null()
        || visitor.is_none()
        || width == 0
        || height == 0
        || width > u32::MAX as usize
        || height > u32::MAX as usize
        || !matches!(channels, 1 | 3 | 4)
        || !matches!(sample_bytes, 1 | 2)
    {
        return -1;
    }
    let Some(bytes) = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(channels))
        .and_then(|s| s.checked_mul(sample_bytes))
    else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    if sample_bytes == 2 && !src.cast::<u16>().is_aligned() {
        return -1;
    }
    let src_bytes = unsafe { slice::from_raw_parts(src, bytes) };
    let mut png = Vec::with_capacity((bytes / 4).max(1024));
    let rc = encode_png_to_writer(src_bytes, width, height, channels, sample_bytes, level, ppm_x, ppm_y, &mut png);
    if rc != 0 {
        return rc;
    }
    if let Some(cb) = visitor {
        unsafe { cb(png.as_ptr(), png.len(), context) };
    }
    0
}

/// Stream-encode Gray/RGB/RGBA (`channels` 1/3/4, `sample_bytes` 1/2) directly to a UTF-8 file path.
///
/// # Safety
/// `path_utf8` must be valid for `path_len` bytes, and `src` must be valid for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_save_png_v1(
    path_utf8: *const u8,
    path_len: usize,
    src: *const u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    level: c_int,
    ppm_x: u32,
    ppm_y: u32,
) -> i32 {
    if path_utf8.is_null()
        || path_len == 0
        || path_len > isize::MAX as usize
        || src.is_null()
        || width == 0
        || height == 0
        || width > u32::MAX as usize
        || height > u32::MAX as usize
        || !matches!(channels, 1 | 3 | 4)
        || !matches!(sample_bytes, 1 | 2)
    {
        return -1;
    }
    let path_slice = unsafe { slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_slice) else {
        return -1;
    };
    let Some(bytes) = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(channels))
        .and_then(|s| s.checked_mul(sample_bytes))
    else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    if sample_bytes == 2 && !src.cast::<u16>().is_aligned() {
        return -1;
    }
    let src_bytes = unsafe { slice::from_raw_parts(src, bytes) };
    let Ok(file) = std::fs::File::create(std::path::Path::new(path_str)) else {
        return -3;
    };
    let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
    let rc = encode_png_to_writer(src_bytes, width, height, channels, sample_bytes, level, ppm_x, ppm_y, &mut writer);
    if rc != 0 {
        return rc;
    }
    if std::io::Write::flush(&mut writer).is_err() {
        return -3;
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

    #[test]
    fn encode_png_v2_gray8_rgba8_adaptive_and_phys() {
        let (w, h) = (64usize, 48usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                rgb[i] = (y * 4) as u8;
                rgb[i + 1] = ((x + y) * 2) as u8;
                rgb[i + 2] = 128;
            }
        }
        let mut out_l1: Vec<u8> = Vec::new();
        let mut out_l9: Vec<u8> = Vec::new();
        unsafe {
            assert_eq!(
                mars_isp_encode_png_v2(rgb.as_ptr(), w, h, 3, 1, 1, 11811, 11811, Some(collect_cb), (&raw mut out_l1).cast()),
                0
            );
            assert_eq!(
                mars_isp_encode_png_v2(rgb.as_ptr(), w, h, 3, 1, 9, 11811, 11811, Some(collect_cb), (&raw mut out_l9).cast()),
                0
            );
        }
        assert!(out_l9.windows(4).any(|w4| w4 == b"pHYs"));
        assert!(out_l9.len() <= out_l1.len());

        let rgba = vec![200u8; 8 * 8 * 4];
        let mut out_rgba: Vec<u8> = Vec::new();
        unsafe {
            assert_eq!(
                mars_isp_encode_png_v2(rgba.as_ptr(), 8, 8, 4, 1, 6, 0, 0, Some(collect_cb), (&raw mut out_rgba).cast()),
                0
            );
        }
        assert_eq!(out_rgba[25], 6); // RGBA color type

        let gray8 = vec![77u8; 8 * 8];
        let mut out_g8: Vec<u8> = Vec::new();
        unsafe {
            assert_eq!(
                mars_isp_encode_png_v2(gray8.as_ptr(), 8, 8, 1, 1, 6, 0, 0, Some(collect_cb), (&raw mut out_g8).cast()),
                0
            );
        }
        assert_eq!(out_g8[24], 8);
        assert_eq!(out_g8[25], 0);
    }
}
