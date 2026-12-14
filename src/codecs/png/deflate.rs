use core::ffi::c_int;
use flate2::{Compress, Compression, FlushCompress, Status};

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
pub(super) fn adler32_combine(a1: u32, a2: u32, len2: usize) -> u32 {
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

pub(super) fn compress_raw_strip(strip: &[u8], level: u32, finish: bool) -> Option<(Vec<u8>, u32, usize)> {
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

pub(super) fn zlib_header_for_level(z_level: u32) -> [u8; 2] {
    match z_level {
        0..=1 => [0x78, 0x01],
        2..=5 => [0x78, 0x5E],
        6 => [0x78, 0x9C],
        _ => [0x78, 0xDA],
    }
}

pub(super) fn compress_zlib_parallel(src: &[u8], level: c_int, rows: usize, scan_stride: usize) -> Option<Vec<u8>> {
    let z_level = level.clamp(0, 9) as u32;
    let (body, adler) = compress_parallel_raw(src, z_level, rows, scan_stride, true, 1)?;
    let mut out = Vec::with_capacity(2 + body.len() + 4);
    out.extend_from_slice(&zlib_header_for_level(z_level));
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler.to_be_bytes());
    Some(out)
}
