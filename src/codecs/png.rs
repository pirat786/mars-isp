//! Fast parallel PNG encoder (RGB8, RGB16, Gray16) and incremental BGR strip compressor via flate2 (zlib-rs SIMD).
use core::ffi::{c_int, c_void};
use core::slice;
use flate2::{Compress, Compression, FlushCompress, Status};

pub type PngVisitor = unsafe extern "C" fn(*const u8, usize, *mut c_void);

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn adler32_avx2(adler: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::*;
    const MOD: u64 = 65521;
    let mut s1 = u64::from(adler & 0xFFFF);
    let mut s2 = u64::from((adler >> 16) & 0xFFFF);
    let zero = _mm256_setzero_si256();
    let ones16 = _mm256_set1_epi16(1);
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
    );

    // 128 * 32 = 4096 <= 5552 (NMAX)
    for chunk in data.chunks(4096) {
        let len = chunk.len();
        let blocks = len / 32;
        let mut i = 0usize;
        if blocks > 0 {
            let mut v_s1 = _mm256_setzero_si256();
            let mut v_ps1 = _mm256_setzero_si256();
            let mut v_s2 = _mm256_setzero_si256();
            s2 += s1 * (blocks * 32) as u64;
            while i + 32 <= len {
                let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().add(i).cast::<__m256i>()) };
                v_ps1 = _mm256_add_epi32(v_ps1, v_s1);
                v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(v, zero));
                let mad = _mm256_maddubs_epi16(v, weights);
                v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(mad, ones16));
                i += 32;
            }
            let mut a1 = [0u64; 4];
            let mut ap = [0u64; 4];
            let mut a2 = [0u32; 8];
            unsafe {
                _mm256_storeu_si256(a1.as_mut_ptr().cast::<__m256i>(), v_s1);
                _mm256_storeu_si256(ap.as_mut_ptr().cast::<__m256i>(), v_ps1);
                _mm256_storeu_si256(a2.as_mut_ptr().cast::<__m256i>(), v_s2);
            }
            s1 += a1[0] + a1[1] + a1[2] + a1[3];
            let ps1_sum = ap[0] + ap[1] + ap[2] + ap[3];
            let s2_mad: u64 = a2.iter().map(|&x| u64::from(x)).sum();
            s2 += ps1_sum * 32 + s2_mad;
        }
        for &b in &chunk[i..] {
            s1 += u64::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    ((s2 as u32) << 16) | (s1 as u32)
}

#[inline]
pub(crate) fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if crate::has_avx2() && data.len() >= 64 {
        return unsafe { adler32_avx2(adler, data) };
    }
    const MOD: u32 = 65521;
    let mut s1 = adler & 0xFFFF;
    let mut s2 = (adler >> 16) & 0xFFFF;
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
fn adler32(data: &[u8]) -> u32 {
    adler32_update(1, data)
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

pub(crate) fn write_chunk_parts<W: std::io::Write>(w: &mut W, tag: &[u8; 4], parts: &[&[u8]]) -> std::io::Result<()> {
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

fn write_stored_deflate(strip: &[u8], finish: bool) -> Vec<u8> {
    const MAX_BLK: usize = 65_535;
    if strip.is_empty() {
        let bfinal = u8::from(finish);
        return vec![bfinal, 0, 0, 0xFF, 0xFF];
    }
    let n_blocks = strip.len().div_ceil(MAX_BLK);
    let mut out = Vec::with_capacity(strip.len() + n_blocks * 5);
    let mut off = 0usize;
    for blk_idx in 0..n_blocks {
        let len = (strip.len() - off).min(MAX_BLK);
        let is_last = finish && (blk_idx + 1 == n_blocks);
        let len_u16 = len as u16;
        let nlen_u16 = !len_u16;
        out.push(u8::from(is_last));
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&nlen_u16.to_le_bytes());
        out.extend_from_slice(&strip[off..off + len]);
        off += len;
    }
    out
}

fn is_incompressible_strip(strip: &[u8]) -> bool {
    const PROBE: usize = 2048;
    if strip.len() < 32_768 {
        return false;
    }
    let offsets = [0, (strip.len() / 2).saturating_sub(PROBE / 2), strip.len() - PROBE];
    let mut tmp = Vec::with_capacity(PROBE + 64);
    for off in offsets {
        let sample = &strip[off..off + PROBE];
        let mut comp = Compress::new(Compression::fast(), false);
        tmp.clear();
        if comp.compress_vec(sample, &mut tmp, FlushCompress::Finish).is_err() {
            return false;
        }
        if tmp.len() < PROBE {
            return false;
        }
    }
    true
}

fn compress_raw_strip(strip: &[u8], level: u32, finish: bool) -> Option<(Vec<u8>, u32, usize)> {
    if level == 0 || is_incompressible_strip(strip) {
        return Some((write_stored_deflate(strip, finish), adler32(strip), strip.len()));
    }
    if level >= 6 {
        use zlib_rs::{
            c_api::z_stream,
            deflate::{deflate, end, init, tune, DeflateStream},
            DeflateConfig, DeflateFlush, ReturnCode, Strategy,
        };
        let max_out = strip.len() + (strip.len() / 16384 + 2) * 16 + 128;
        let mut out: Vec<u8> = Vec::with_capacity(max_out);
        let strategy = if level <= 7 { Strategy::Filtered } else { Strategy::Default };
        let wbits = if level >= 8 { -14 } else { -15 };
        let cfg = DeflateConfig {
            level: level as i32,
            window_bits: wbits,
            mem_level: 9,
            strategy,
            ..DeflateConfig::default()
        };
        let mut stream = z_stream::default();
        if init(&mut stream, cfg) != ReturnCode::Ok {
            return None;
        }
        if let Some(ds) = unsafe { DeflateStream::from_stream_mut(&mut stream) } {
            if level >= 8 {
                // Cap max_chain at 256 (vs 4096) for libdeflate-like speed on noisy image textures
                tune(ds, 16, 64, 128, 256);
            }
        } else {
            return None;
        }
        let flush = if finish { DeflateFlush::Finish } else { DeflateFlush::FullFlush };
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        loop {
            if out_off == out.capacity() {
                out.reserve(4096);
            }
            let spare = out.spare_capacity_mut();
            let avail_in = (strip.len() - in_off).min(u32::MAX as usize) as u32;
            let avail_out = (spare.len() - out_off).min(u32::MAX as usize) as u32;
            stream.next_in = unsafe { strip.as_ptr().add(in_off) as *mut u8 };
            stream.avail_in = avail_in;
            stream.next_out = unsafe { spare.as_mut_ptr().add(out_off) as *mut u8 };
            stream.avail_out = avail_out;
            let prev_in = stream.total_in;
            let prev_out = stream.total_out;
            let Some(ds) = (unsafe { DeflateStream::from_stream_mut(&mut stream) }) else {
                return None;
            };
            let rc = deflate(ds, flush);
            in_off += (stream.total_in - prev_in) as usize;
            out_off += (stream.total_out - prev_out) as usize;
            match rc {
                ReturnCode::StreamEnd => break,
                ReturnCode::Ok | ReturnCode::BufError => {
                    if !finish && in_off == strip.len() && out_off < out.capacity() {
                        break;
                    }
                    if out_off == out.capacity() {
                        out.reserve(4096);
                    }
                }
                _ => {
                    if let Some(ds) = unsafe { DeflateStream::from_stream_mut(&mut stream) } {
                        let _ = end(ds);
                    }
                    return None;
                }
            }
        }
        if let Some(ds) = unsafe { DeflateStream::from_stream_mut(&mut stream) } {
            let _ = end(ds);
        }
        unsafe { out.set_len(out_off); }
        return Some((out, adler32(strip), strip.len()));
    }
    let mut comp = Compress::new(Compression::new(level), false);
    let max_out = strip.len() + (strip.len() / 16384 + 2) * 16 + 64;
    let mut out = Vec::with_capacity(max_out);
    let flush = if finish { FlushCompress::Finish } else { FlushCompress::Full };
    let mut in_off = 0usize;

    loop {
        if out.len() == out.capacity() {
            out.reserve(4096);
        }
        let prev_in = comp.total_in();
        let status = comp.compress_vec(&strip[in_off..], &mut out, flush).ok()?;
        in_off += (comp.total_in() - prev_in) as usize;
        match status {
            Status::StreamEnd => break,
            Status::Ok | Status::BufError => {
                if !finish && in_off == strip.len() && out.len() < out.capacity() {
                    break;
                }
                if out.len() == out.capacity() {
                    out.reserve(4096);
                }
            }
        }
    }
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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn filter_row_sub_avx2(row: &[u8], bpp: usize, out: &mut [u8]) -> usize {
    use core::arch::x86_64::*;
    let n = row.len();
    let mut i = bpp;
    while i + 32 <= n {
        let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(i).cast::<__m256i>()) };
        let prev = unsafe { _mm256_loadu_si256(row.as_ptr().add(i - bpp).cast::<__m256i>()) };
        let diff = _mm256_sub_epi8(cur, prev);
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), diff) };
        i += 32;
    }
    i
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn paeth32_avx2(
    cur: core::arch::x86_64::__m256i,
    left: core::arch::x86_64::__m256i,
    up: core::arch::x86_64::__m256i,
    upleft: core::arch::x86_64::__m256i,
    maskff: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let paeth16 = |c128: __m128i, a128: __m128i, b128: __m128i, ul128: __m128i| -> __m256i {
        let c16 = _mm256_cvtepu8_epi16(c128);
        let a16 = _mm256_cvtepu8_epi16(a128);
        let b16 = _mm256_cvtepu8_epi16(b128);
        let ul16 = _mm256_cvtepu8_epi16(ul128);
        let pa = _mm256_abs_epi16(_mm256_sub_epi16(b16, ul16));
        let pb = _mm256_abs_epi16(_mm256_sub_epi16(a16, ul16));
        let pc = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_add_epi16(a16, b16), _mm256_add_epi16(ul16, ul16)));
        let min_ab = _mm256_min_epi16(pa, pb);
        let min_all = _mm256_min_epi16(min_ab, pc);
        let ma = _mm256_cmpeq_epi16(pa, min_all);
        let mb = _mm256_cmpeq_epi16(pb, min_all);
        let pred = _mm256_blendv_epi8(ul16, b16, mb);
        let pred = _mm256_blendv_epi8(pred, a16, ma);
        _mm256_and_si256(_mm256_sub_epi16(c16, pred), maskff)
    };
    let lo = paeth16(
        _mm256_castsi256_si128(cur),
        _mm256_castsi256_si128(left),
        _mm256_castsi256_si128(up),
        _mm256_castsi256_si128(upleft),
    );
    let hi = paeth16(
        _mm256_extracti128_si256::<1>(cur),
        _mm256_extracti128_si256::<1>(left),
        _mm256_extracti128_si256::<1>(up),
        _mm256_extracti128_si256::<1>(upleft),
    );
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(lo, hi))
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn filter_row_adaptive_avx2(row: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8]) -> u8 {
    use core::arch::x86_64::*;
    let n = row.len();
    let zero = _mm256_setzero_si256();
    let mask7f = _mm256_set1_epi8(0x7F);
    let maskff = _mm256_set1_epi16(0x00FF);

    #[inline(always)]
    unsafe fn hsum_sad(v: __m256i) -> u64 {
        let mut a = [0u64; 4];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast::<__m256i>(), v) };
        a[0] + a[1] + a[2] + a[3]
    }

    // Score None (0) & Sub (1)
    let mut v_none = zero;
    let mut v_sub = zero;
    let mut s_none = 0u64;
    let mut s_sub = 0u64;
    for i in 0..bpp.min(n) {
        let v = (row[i] as i8 as i32).unsigned_abs() as u64;
        s_none += v;
        s_sub += v;
    }
    let mut i = bpp;
    while i + 32 <= n {
        let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(i).cast::<__m256i>()) };
        let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(i - bpp).cast::<__m256i>()) };
        v_none = _mm256_add_epi64(v_none, _mm256_sad_epu8(_mm256_abs_epi8(cur), zero));
        v_sub = _mm256_add_epi64(v_sub, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, left)), zero));
        i += 32;
    }
    s_none += unsafe { hsum_sad(v_none) };
    s_sub += unsafe { hsum_sad(v_sub) };
    for j in i..n {
        s_none += (row[j] as i8 as i32).unsigned_abs() as u64;
        s_sub += (row[j].wrapping_sub(row[j - bpp]) as i8 as i32).unsigned_abs() as u64;
    }

    let mut best_type = 0u8;
    let mut best_score = s_none;
    if s_sub < best_score {
        best_score = s_sub;
        best_type = 1;
    }

    if let Some(pr) = prev {
        // Score Up (2), Avg (3), Paeth (4)
        let mut v_up = zero;
        let mut v_avg = zero;
        let mut v_paeth = zero;
        let mut s_up = 0u64;
        let mut s_avg = 0u64;
        let mut s_paeth = 0u64;
        for j in 0..bpp.min(n) {
            let u = (row[j].wrapping_sub(pr[j]) as i8 as i32).unsigned_abs() as u64;
            s_up += u;
            s_paeth += u;
            let avg = pr[j] >> 1;
            s_avg += (row[j].wrapping_sub(avg) as i8 as i32).unsigned_abs() as u64;
        }
        let mut k = bpp;
        while k + 32 <= n {
            let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(k).cast::<__m256i>()) };
            let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(k - bpp).cast::<__m256i>()) };
            let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(k).cast::<__m256i>()) };
            let upleft = unsafe { _mm256_loadu_si256(pr.as_ptr().add(k - bpp).cast::<__m256i>()) };

            // Up
            v_up = _mm256_add_epi64(v_up, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, up)), zero));

            // Avg: floor((left + up) / 2) = (left & up) + ((left ^ up) >> 1)
            let xor_lu = _mm256_xor_si256(left, up);
            let shr = _mm256_and_si256(_mm256_srli_epi16(xor_lu, 1), mask7f);
            let avg = _mm256_add_epi8(_mm256_and_si256(left, up), shr);
            v_avg = _mm256_add_epi64(v_avg, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, avg)), zero));

            let p_diff = unsafe { paeth32_avx2(cur, left, up, upleft, maskff) };
            v_paeth = _mm256_add_epi64(v_paeth, _mm256_sad_epu8(_mm256_abs_epi8(p_diff), zero));
            k += 32;
        }
        s_up += unsafe { hsum_sad(v_up) };
        s_avg += unsafe { hsum_sad(v_avg) };
        s_paeth += unsafe { hsum_sad(v_paeth) };
        for j in k..n {
            s_up += (row[j].wrapping_sub(pr[j]) as i8 as i32).unsigned_abs() as u64;
            let avg = ((u16::from(row[j - bpp]) + u16::from(pr[j])) >> 1) as u8;
            s_avg += (row[j].wrapping_sub(avg) as i8 as i32).unsigned_abs() as u64;
            let p = paeth_predictor(row[j - bpp], pr[j], pr[j - bpp]);
            s_paeth += (row[j].wrapping_sub(p) as i8 as i32).unsigned_abs() as u64;
        }
        if s_up < best_score {
            best_score = s_up;
            best_type = 2;
        }
        if s_avg < best_score {
            best_score = s_avg;
            best_type = 3;
        }
        if s_paeth < best_score {
            best_type = 4;
        }
    }

    // Write winning filter once
    match best_type {
        0 => dst.copy_from_slice(row),
        1 => {
            dst[..bpp.min(n)].copy_from_slice(&row[..bpp.min(n)]);
            let start = unsafe { filter_row_sub_avx2(row, bpp, dst) };
            for j in start..n {
                dst[j] = row[j].wrapping_sub(row[j - bpp]);
            }
        }
        2 => {
            let pr = prev.unwrap();
            let mut j = 0usize;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), _mm256_sub_epi8(cur, up)) };
                j += 32;
            }
            for x in j..n {
                dst[x] = row[x].wrapping_sub(pr[x]);
            }
        }
        3 => {
            let pr = prev.unwrap();
            for j in 0..bpp.min(n) {
                dst[j] = row[j].wrapping_sub(pr[j] >> 1);
            }
            let mut j = bpp;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                let xor_lu = _mm256_xor_si256(left, up);
                let shr = _mm256_and_si256(_mm256_srli_epi16(xor_lu, 1), mask7f);
                let avg = _mm256_add_epi8(_mm256_and_si256(left, up), shr);
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), _mm256_sub_epi8(cur, avg)) };
                j += 32;
            }
            for x in j..n {
                let avg = ((u16::from(row[x - bpp]) + u16::from(pr[x])) >> 1) as u8;
                dst[x] = row[x].wrapping_sub(avg);
            }
        }
        _ => {
            let pr = prev.unwrap();
            for j in 0..bpp.min(n) {
                dst[j] = row[j].wrapping_sub(pr[j]);
            }
            let mut j = bpp;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                let upleft = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let p_diff = unsafe { paeth32_avx2(cur, left, up, upleft, maskff) };
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), p_diff) };
                j += 32;
            }
            for x in j..n {
                let p = paeth_predictor(row[x - bpp], pr[x], pr[x - bpp]);
                dst[x] = row[x].wrapping_sub(p);
            }
        }
    }
    best_type
}

fn filter_row_adaptive_u8_ret(row: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8], _cand: &mut [u8]) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if crate::has_avx2() && row.len() >= 64 {
        return unsafe { filter_row_adaptive_avx2(row, prev, bpp, dst) };
    }
    let cand = _cand;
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
    let target_tasks = if z_level >= 7 && threads > 1 { (threads * 4).min(height) } else { threads };
    let rows_per = height.div_ceil(target_tasks);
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
                    #[allow(unused_mut)]
                    let mut start = bpp;
                    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                    if crate::has_avx2() && row_bytes >= bpp + 32 {
                        start = unsafe { filter_row_sub_avx2(row, bpp, out) };
                    }
                    for i in start..row_bytes {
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
#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn filter_row_sub_bgr_to_rgb_avx2(sr: &[u8], out: &mut [u8], row_bytes: usize) -> usize {
    use core::arch::x86_64::*;
    let shuf = _mm_setr_epi8(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, -1, -1, -1, -1);
    let mut x = 3usize;
    unsafe {
        let sp = sr.as_ptr();
        let dp = out.as_mut_ptr();
        while x + 16 <= row_bytes {
            let cur = _mm_loadu_si128(sp.add(x).cast());
            let prev = _mm_loadu_si128(sp.add(x - 3).cast());
            let diff = _mm_sub_epi8(cur, prev);
            let rgb = _mm_shuffle_epi8(diff, shuf);
            _mm_storeu_si128(dp.add(x).cast(), rgb);
            x += 12;
        }
    }
    x
}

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
    let Some(_scan_len) = row_bytes.checked_add(1).and_then(|v| v.checked_mul(height)) else {
        return -1;
    };
    if samples > isize::MAX as usize {
        return -1;
    }

    let src = unsafe { slice::from_raw_parts(bgr, samples) };
    let z_level = level.clamp(0, 9) as u32;
    let scan_stride = row_bytes + 1;
    let threads = crate::parallel_threads(height, samples, 131_072);
    let rows_per = height.div_ceil(threads);
    let n_strips = height.div_ceil(rows_per);

    let slots: Vec<std::sync::Mutex<Option<(Vec<u8>, u32, usize)>>> =
        (0..n_strips).map(|_| std::sync::Mutex::new(None)).collect();

    crate::parallel_for(n_strips, threads, |s_idx| {
        let y0 = s_idx * rows_per;
        let y1 = (y0 + rows_per).min(height);
        let strip_h = y1 - y0;
        let mut strip_raw = vec![0u8; strip_h * scan_stride];
        for ly in 0..strip_h {
            let abs_y = y0 + ly;
            let sr = &src[abs_y * row_bytes..(abs_y + 1) * row_bytes];
            let dr = &mut strip_raw[ly * scan_stride..(ly + 1) * scan_stride];
            dr[0] = 1;
            let out = &mut dr[1..];
            out[0] = sr[2];
            out[1] = sr[1];
            out[2] = sr[0];
            #[allow(unused_mut)]
            let mut x_start = 3usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if crate::has_avx2() && row_bytes >= 19 {
                x_start = unsafe { filter_row_sub_bgr_to_rgb_avx2(sr, out, row_bytes) };
            }
            for x in (x_start..row_bytes).step_by(3) {
                out[x] = sr[x + 2].wrapping_sub(sr[x - 1]);
                out[x + 1] = sr[x + 1].wrapping_sub(sr[x - 2]);
                out[x + 2] = sr[x].wrapping_sub(sr[x - 3]);
            }
        }
        let res = compress_raw_strip(&strip_raw, z_level, false);
        drop(strip_raw);
        if let Ok(mut g) = slots[s_idx].lock() {
            *g = res;
        }
    });

    let mut total = 0usize;
    let mut strips = Vec::with_capacity(n_strips);
    for m in slots {
        let Some(item) = m.into_inner().ok().flatten() else {
            return -2;
        };
        total += item.0.len();
        strips.push(item);
    }
    let mut compressed = Vec::with_capacity(total);
    let mut new_adler = adler_in;
    for (body, a, len) in strips {
        compressed.extend_from_slice(&body);
        new_adler = adler32_combine(new_adler, a, len);
    }

    unsafe {
        *adler_out = new_adler;
        if let Some(cb) = visitor {
            cb(compressed.as_ptr(), compressed.len(), context);
        }
    }
    0
}

pub(crate) fn decode_png_bytes(data: &[u8]) -> Option<(Vec<u8>, usize, usize, usize, usize)> {
    use std::io::Read;

    if data.len() < 8 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut have_ihdr = false;
    let mut plte: &[u8] = &[];
    let mut idat_chunks: Vec<&[u8]> = Vec::new();
    let mut idat_total = 0usize;

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(len)?;
        let crc_end = payload_end.checked_add(4)?;
        if crc_end > data.len() {
            return None;
        }
        let payload = &data[payload_start..payload_end];
        match ctype {
            b"IHDR" => {
                if have_ihdr || pos != 8 || payload.len() != 13 {
                    return None;
                }
                w = u32::from_be_bytes(payload[0..4].try_into().ok()?) as usize;
                h = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
                bit_depth = payload[8];
                color_type = payload[9];
                if w == 0 || h == 0 || payload[10] != 0 || payload[11] != 0 || payload[12] != 0 {
                    return None;
                }
                if !matches!((color_type, bit_depth), (0 | 2 | 4 | 6, 8 | 16) | (3, 8)) {
                    return None;
                }
                have_ihdr = true;
            }
            b"PLTE" => plte = payload,
            b"IDAT" => {
                idat_chunks.push(payload);
                idat_total = idat_total.checked_add(payload.len())?;
            }
            b"IEND" => break,
            _ => {}
        }
        pos = crc_end;
    }
    if !have_ihdr || idat_total == 0 {
        return None;
    }

    let raw_ch = match color_type {
        0 | 3 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return None,
    };
    let sample_bytes = usize::from(bit_depth / 8);
    let bpp = raw_ch * sample_bytes;
    let row_bytes = w.checked_mul(bpp)?;
    let expected_raw = row_bytes.checked_add(1)?.checked_mul(h)?;

    let mut raw = vec![0u8; expected_raw];
    if idat_chunks.len() == 1 {
        let mut decoder = flate2::read::ZlibDecoder::new(idat_chunks[0]);
        decoder.read_exact(&mut raw).ok()?;
    } else {
        let mut joined = Vec::with_capacity(idat_total);
        for c in idat_chunks {
            joined.extend_from_slice(c);
        }
        let mut decoder = flate2::read::ZlibDecoder::new(joined.as_slice());
        decoder.read_exact(&mut raw).ok()?;
    }

    let mut pixels = vec![0u8; row_bytes.checked_mul(h)?];
    for y in 0..h {
        let src_row = &raw[y * (row_bytes + 1)..(y + 1) * (row_bytes + 1)];
        let ftype = src_row[0];
        let filt = &src_row[1..];
        let dst_off = y * row_bytes;
        let (prev_rows, cur_rows) = pixels.split_at_mut(dst_off);
        let cur = &mut cur_rows[..row_bytes];
        let prev = if y > 0 { &prev_rows[dst_off - row_bytes..] } else { &[] };

        match ftype {
            0 => cur.copy_from_slice(filt),
            1 => {
                cur[..bpp].copy_from_slice(&filt[..bpp]);
                for i in bpp..row_bytes {
                    cur[i] = filt[i].wrapping_add(cur[i - bpp]);
                }
            }
            2 => {
                if y == 0 {
                    cur.copy_from_slice(filt);
                } else {
                    #[allow(unused_mut)]
                    let mut i = 0usize;
                    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                    if crate::has_avx2() && row_bytes >= 32 {
                        unsafe {
                            use core::arch::x86_64::*;
                            while i + 32 <= row_bytes {
                                let fv = _mm256_loadu_si256(filt.as_ptr().add(i).cast());
                                let pv = _mm256_loadu_si256(prev.as_ptr().add(i).cast());
                                _mm256_storeu_si256(cur.as_mut_ptr().add(i).cast(), _mm256_add_epi8(fv, pv));
                                i += 32;
                            }
                        }
                    }
                    for j in i..row_bytes {
                        cur[j] = filt[j].wrapping_add(prev[j]);
                    }
                }
            }
            3 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&filt[..bpp]);
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(cur[i - bpp] >> 1);
                    }
                } else {
                    for i in 0..bpp {
                        cur[i] = filt[i].wrapping_add(prev[i] >> 1);
                    }
                    for i in bpp..row_bytes {
                        let avg = ((u16::from(cur[i - bpp]) + u16::from(prev[i])) >> 1) as u8;
                        cur[i] = filt[i].wrapping_add(avg);
                    }
                }
            }
            4 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&filt[..bpp]);
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(cur[i - bpp]);
                    }
                } else {
                    for i in 0..bpp {
                        cur[i] = filt[i].wrapping_add(prev[i]);
                    }
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(paeth_predictor(cur[i - bpp], prev[i], prev[i - bpp]));
                    }
                }
            }
            _ => return None,
        }
    }

    if sample_bytes == 2 {
        #[cfg(target_endian = "little")]
        for pair in pixels.chunks_exact_mut(2) {
            pair.swap(0, 1);
        }
    }

    match color_type {
        3 => {
            if plte.len() < 3 || plte.len() % 3 != 0 {
                return None;
            }
            let n_entries = plte.len() / 3;
            let mut rgb = vec![0u8; w.checked_mul(h)?.checked_mul(3)?];
            for (i, &idx) in pixels.iter().enumerate() {
                let ci = usize::from(idx);
                if ci >= n_entries {
                    return None;
                }
                rgb[i * 3..i * 3 + 3].copy_from_slice(&plte[ci * 3..ci * 3 + 3]);
            }
            Some((rgb, w, h, 3, 1))
        }
        4 => {
            let out_bytes = w.checked_mul(h)?.checked_mul(4)?.checked_mul(sample_bytes)?;
            let mut rgba = vec![0u8; out_bytes];
            for (src_px, dst_px) in pixels.chunks_exact(2 * sample_bytes).zip(rgba.chunks_exact_mut(4 * sample_bytes)) {
                let (g, a) = src_px.split_at(sample_bytes);
                dst_px[0..sample_bytes].copy_from_slice(g);
                dst_px[sample_bytes..2 * sample_bytes].copy_from_slice(g);
                dst_px[2 * sample_bytes..3 * sample_bytes].copy_from_slice(g);
                dst_px[3 * sample_bytes..4 * sample_bytes].copy_from_slice(a);
            }
            Some((rgba, w, h, 4, sample_bytes))
        }
        _ => Some((pixels, w, h, raw_ch, sample_bytes)),
    }
}

/// Decode PNG bytes (8/16-bit Gray/RGB/RGBA/GA/Palette) and deliver raw pixels to `visitor`.
///
/// # Safety
/// `data` must be valid for `len` bytes, and `visitor` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_decode_png_v1(
    data: *const u8,
    len: usize,
    visitor: crate::ImageDecodeVisitor,
    context: *mut c_void,
) -> i32 {
    let Some(visit) = visitor else { return -1 };
    let Some(bytes) = (unsafe { crate::ffi_slice(data, len) }) else {
        return -1;
    };
    let Some((pixels, w, h, ch, sb)) = decode_png_bytes(bytes) else {
        return -2;
    };
    unsafe { visit(pixels.as_ptr(), pixels.len(), w, h, ch, sb, context) };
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
