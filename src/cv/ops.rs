//! Classical computer-vision operations: CLAHE, median blur, threshold/Otsu,
//! in-range/masked copy, Laplacian/focus score, filter2D, integral image, and template matching.
use crate::{
    checked_samples, ffi_slice, ffi_slice_mut, parallel_for, parallel_rows_mut,
    parallel_threads, parallel_zip_rows,
};

#[inline(always)]
pub(super) fn clamp_idx(i: isize, len: usize) -> usize {
    i.clamp(0, (len - 1) as isize) as usize
}

// ============================================================================
// 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
// ============================================================================

fn build_clahe_tile_lut(hist: &[u32], tile_pixels: usize, clip_limit: f32, max_val: usize) -> Vec<u32> {
    let bins = hist.len();
    let mut clipped = hist.to_vec();
    if clip_limit > 0.0 && tile_pixels > 0 {
        let limit = ((f64::from(clip_limit) * (tile_pixels as f64 / bins as f64)).round() as u32).max(1);
        let mut excess = 0u64;
        for c in &mut clipped {
            if *c > limit {
                excess += u64::from(*c - limit);
                *c = limit;
            }
        }
        let redist = (excess / bins as u64) as u32;
        let rem = (excess % bins as u64) as usize;
        if redist > 0 {
            for c in &mut clipped {
                *c += redist;
            }
        }
        if rem > 0 {
            let step = (bins / rem).max(1);
            let mut i = 0usize;
            let mut left = rem;
            while left > 0 && i < bins {
                clipped[i] += 1;
                left -= 1;
                i += step;
            }
        }
    }

    let mut lut = vec![0u32; bins];
    let mut cdf = 0u64;
    let total = tile_pixels.max(1) as f64;
    let max_f = max_val as f64;
    for (i, &c) in clipped.iter().enumerate() {
        cdf += u64::from(c);
        lut[i] = ((cdf as f64 / total) * max_f + 0.5).clamp(0.0, max_f) as u32;
    }
    lut
}

fn clahe_plane_u8(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ch: usize,
    c_off: usize,
    clip_limit: f32,
    gx: usize,
    gy: usize,
) {
    let n_tiles = gx * gy;
    let mut flat_luts = vec![0u8; n_tiles * 256 + 4];
    parallel_rows_mut(&mut flat_luts[..n_tiles * 256], 256, n_tiles, n_tiles * 256, 1, |t0, chunk| {
        for (dt, lut_out) in chunk.chunks_exact_mut(256).enumerate() {
            let t_id = t0 + dt;
            let ty = t_id / gx;
            let tx = t_id % gx;
            let y0 = ty * h / gy;
            let y1 = (ty + 1) * h / gy;
            let x0 = tx * w / gx;
            let x1 = (tx + 1) * w / gx;
            let mut h0 = [0u32; 256];
            let mut h1 = [0u32; 256];
            let mut h2 = [0u32; 256];
            let mut h3 = [0u32; 256];
            for y in y0..y1 {
                let row = &src[y * w * ch..];
                if ch == 1 {
                    let mut chunks = row[x0..x1].chunks_exact(4);
                    for c4 in &mut chunks {
                        h0[usize::from(c4[0])] += 1;
                        h1[usize::from(c4[1])] += 1;
                        h2[usize::from(c4[2])] += 1;
                        h3[usize::from(c4[3])] += 1;
                    }
                    for &v in chunks.remainder() {
                        h0[usize::from(v)] += 1;
                    }
                } else {
                    for x in x0..x1 {
                        h0[usize::from(row[x * ch + c_off])] += 1;
                    }
                }
            }
            for i in 0..256 {
                h0[i] += h1[i] + h2[i] + h3[i];
            }
            let lut_u32 = build_clahe_tile_lut(&h0, (y1 - y0) * (x1 - x0), clip_limit, 255);
            for (d, &v) in lut_out.iter_mut().zip(lut_u32.iter()) {
                *d = v as u8;
            }
        }
    });

    let tile_w = (w as f32) / (gx as f32);
    let tile_h = (h as f32) / (gy as f32);
    let mut wx_arr: Vec<u16> = Vec::with_capacity(w);
    let mut spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(gx + 1);
    let mut cur_pair = (usize::MAX, usize::MAX);
    let mut span_start = 0usize;
    for x in 0..w {
        let fx = (x as f32 + 0.5) / tile_w - 0.5;
        let tx0 = (fx.floor() as isize).clamp(0, (gx - 1) as isize) as usize;
        let tx1 = (tx0 + 1).min(gx - 1);
        let wx = ((fx - tx0 as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u16;
        wx_arr.push(wx);
        if (tx0, tx1) != cur_pair {
            if x > span_start {
                spans.push((span_start, x, cur_pair.0 * 256, cur_pair.1 * 256));
            }
            cur_pair = (tx0, tx1);
            span_start = x;
        }
    }
    if w > span_start {
        spans.push((span_start, w, cur_pair.0 * 256, cur_pair.1 * 256));
    }

    let row_elems = w * ch;
    let luts_ref = &flat_luts;
    let wx_ref = &wx_arr;
    let spans_ref = &spans;
    parallel_rows_mut(dst, row_elems, h, w * h, 32_768, |y0, d_chunk| {
        let mut row_luts = vec![0u8; gx * 256];
        let mut last_ty_key = (usize::MAX, usize::MAX, u32::MAX);
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let fy = (y as f32 + 0.5) / tile_h - 0.5;
            let ty0 = (fy.floor() as isize).clamp(0, (gy - 1) as isize) as usize;
            let ty1 = (ty0 + 1).min(gy - 1);
            let wy = ((fy - ty0 as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
            let iwy = 256 - wy;
            if (ty0, ty1, wy) != last_ty_key {
                last_ty_key = (ty0, ty1, wy);
                let l0_base = ty0 * gx * 256;
                let l1_base = ty1 * gx * 256;
                for tx in 0..gx {
                    let off = tx * 256;
                    let src0 = &luts_ref[l0_base + off..l0_base + off + 256];
                    let src1 = &luts_ref[l1_base + off..l1_base + off + 256];
                    let dst_l = &mut row_luts[off..off + 256];
                    for v in 0..256 {
                        let a = u32::from(src0[v]);
                        let b = u32::from(src1[v]);
                        dst_l[v] = ((a * iwy + b * wy + 128) >> 8) as u8;
                    }
                }
            }
            let s_row = &src[y * row_elems..];
            if ch == 1 {
                for &(x0, x1, tx0_off, tx1_off) in spans_ref {
                    let lut0 = &row_luts[tx0_off..tx0_off + 256];
                    if tx0_off == tx1_off {
                        for x in x0..x1 {
                            unsafe {
                                let v = usize::from(*s_row.get_unchecked(x));
                                *d_row.get_unchecked_mut(x) = *lut0.get_unchecked(v);
                            }
                        }
                        continue;
                    }
                    let lut1 = &row_luts[tx1_off..tx1_off + 256];
                    let mut x = x0;
                    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                    unsafe {
                        use core::arch::x86_64::*;
                        let c128 = _mm_set1_epi16(128);
                        let c256 = _mm_set1_epi16(256);
                        while x + 8 <= x1 {
                            let s0 = usize::from(*s_row.get_unchecked(x));
                            let s1 = usize::from(*s_row.get_unchecked(x + 1));
                            let s2 = usize::from(*s_row.get_unchecked(x + 2));
                            let s3 = usize::from(*s_row.get_unchecked(x + 3));
                            let s4 = usize::from(*s_row.get_unchecked(x + 4));
                            let s5 = usize::from(*s_row.get_unchecked(x + 5));
                            let s6 = usize::from(*s_row.get_unchecked(x + 6));
                            let s7 = usize::from(*s_row.get_unchecked(x + 7));
                            let v0 = _mm_set_epi16(
                                i16::from(*lut0.get_unchecked(s7)),
                                i16::from(*lut0.get_unchecked(s6)),
                                i16::from(*lut0.get_unchecked(s5)),
                                i16::from(*lut0.get_unchecked(s4)),
                                i16::from(*lut0.get_unchecked(s3)),
                                i16::from(*lut0.get_unchecked(s2)),
                                i16::from(*lut0.get_unchecked(s1)),
                                i16::from(*lut0.get_unchecked(s0)),
                            );
                            let v1 = _mm_set_epi16(
                                i16::from(*lut1.get_unchecked(s7)),
                                i16::from(*lut1.get_unchecked(s6)),
                                i16::from(*lut1.get_unchecked(s5)),
                                i16::from(*lut1.get_unchecked(s4)),
                                i16::from(*lut1.get_unchecked(s3)),
                                i16::from(*lut1.get_unchecked(s2)),
                                i16::from(*lut1.get_unchecked(s1)),
                                i16::from(*lut1.get_unchecked(s0)),
                            );
                            let wx = _mm_loadu_si128(wx_ref.as_ptr().add(x).cast());
                            let iwx = _mm_sub_epi16(c256, wx);
                            let sum = _mm_add_epi16(
                                _mm_add_epi16(_mm_mullo_epi16(v0, iwx), _mm_mullo_epi16(v1, wx)),
                                c128,
                            );
                            let out16 = _mm_srli_epi16::<8>(sum);
                            _mm_storel_epi64(d_row.as_mut_ptr().add(x).cast(), _mm_packus_epi16(out16, out16));
                            x += 8;
                        }
                    }
                    while x < x1 {
                        let wx = i32::from(unsafe { *wx_ref.get_unchecked(x) });
                        let v = usize::from(unsafe { *s_row.get_unchecked(x) });
                        let v0 = i32::from(unsafe { *lut0.get_unchecked(v) });
                        let v1 = i32::from(unsafe { *lut1.get_unchecked(v) });
                        unsafe {
                            *d_row.get_unchecked_mut(x) = (v0 + (((v1 - v0) * wx + 128) >> 8)) as u8;
                        }
                        x += 1;
                    }
                }
            } else {
                for &(x0, x1, tx0_off, tx1_off) in spans_ref {
                    let lut0 = &row_luts[tx0_off..tx0_off + 256];
                    let lut1 = &row_luts[tx1_off..tx1_off + 256];
                    for x in x0..x1 {
                        let wx = i32::from(unsafe { *wx_ref.get_unchecked(x) });
                        let v = usize::from(unsafe { *s_row.get_unchecked(x * ch + c_off) });
                        let v0 = i32::from(unsafe { *lut0.get_unchecked(v) });
                        let v1 = i32::from(unsafe { *lut1.get_unchecked(v) });
                        unsafe {
                            *d_row.get_unchecked_mut(x * ch + c_off) = (v0 + (((v1 - v0) * wx + 128) >> 8)) as u8;
                        }
                    }
                }
            }
        }
    });
}

fn clahe_plane_u16(
    src: &[u16],
    dst: &mut [u16],
    w: usize,
    h: usize,
    ch: usize,
    c_off: usize,
    clip_limit: f32,
    gx: usize,
    gy: usize,
) {
    // 1024-bin quantized histogram for fast cache-friendly u16 CLAHE
    const BINS: usize = 1024;
    let mut luts = Vec::with_capacity(gx * gy);
    for ty in 0..gy {
        let y0 = ty * h / gy;
        let y1 = (ty + 1) * h / gy;
        for tx in 0..gx {
            let x0 = tx * w / gx;
            let x1 = (tx + 1) * w / gx;
            let mut hist = [0u32; BINS];
            for y in y0..y1 {
                let row = &src[y * w * ch..];
                for x in x0..x1 {
                    hist[usize::from(row[x * ch + c_off] >> 6)] += 1;
                }
            }
            luts.push(build_clahe_tile_lut(&hist, (y1 - y0) * (x1 - x0), clip_limit, 65535));
        }
    }

    let tile_w = (w as f32) / (gx as f32);
    let tile_h = (h as f32) / (gy as f32);
    let row_elems = w * ch;
    parallel_rows_mut(dst, row_elems, h, w * h, 32_768, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let fy = (y as f32 + 0.5) / tile_h - 0.5;
            let ty0 = (fy.floor() as isize).clamp(0, (gy - 1) as isize) as usize;
            let ty1 = (ty0 + 1).min(gy - 1);
            let wy = (fy - ty0 as f32).clamp(0.0, 1.0);
            let s_row = &src[y * row_elems..];

            for x in 0..w {
                let fx = (x as f32 + 0.5) / tile_w - 0.5;
                let tx0 = (fx.floor() as isize).clamp(0, (gx - 1) as isize) as usize;
                let tx1 = (tx0 + 1).min(gx - 1);
                let wx = (fx - tx0 as f32).clamp(0.0, 1.0);

                let v = usize::from(s_row[x * ch + c_off] >> 6);
                let v00 = luts[ty0 * gx + tx0][v] as f32;
                let v10 = luts[ty0 * gx + tx1][v] as f32;
                let v01 = luts[ty1 * gx + tx0][v] as f32;
                let v11 = luts[ty1 * gx + tx1][v] as f32;
                let top = v00 + (v10 - v00) * wx;
                let bot = v01 + (v11 - v01) * wx;
                d_row[x * ch + c_off] = (top + (bot - top) * wy + 0.5).clamp(0.0, 65535.0) as u16;
            }
        }
    });
}

/// Adaptive histogram equalization (CLAHE) per channel (`u8`/`u16`, `1/3/4`ch; preserves alpha).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_clahe_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    clip_limit: f32,
    grid_x: usize,
    grid_y: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = checked_samples(width, height, channels) else {
        return -1;
    };
    let gx = grid_x.max(1).min(width);
    let gy = grid_y.max(1).min(height);
    let active = if channels == 4 { 3 } else { channels };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, samples) }, unsafe { ffi_slice_mut(dst, samples) }) else {
                return -1;
            };
            if channels == 4 {
                d.copy_from_slice(s);
            }
            for c in 0..active {
                clahe_plane_u8(s, d, width, height, channels, c, clip_limit, gx, gy);
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), samples) }) else {
                return -1;
            };
            if channels == 4 {
                d.copy_from_slice(s);
            }
            for c in 0..active {
                clahe_plane_u16(s, d, width, height, channels, c, clip_limit, gx, gy);
            }
            0
        }
        _ => -1,
    }
}


// ============================================================================
// 3. Threshold (Binary / Inv / Trunc / ToZero / Otsu), InRange, CopyMasked
// ============================================================================

fn otsu_threshold(hist: &[u32], total: usize) -> usize {
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * f64::from(c);
    }
    let mut sum_b = 0.0f64;
    let mut w_b = 0u64;
    let total_u64 = total as u64;
    let mut max_var = -1.0f64;
    let mut best = 0usize;
    for (i, &c) in hist.iter().enumerate() {
        w_b += u64::from(c);
        if w_b == 0 {
            continue;
        }
        let w_f = total_u64 - w_b;
        if w_f == 0 {
            break;
        }
        sum_b += (i as f64) * f64::from(c);
        let m_b = sum_b / (w_b as f64);
        let m_f = (sum_all - sum_b) / (w_f as f64);
        let diff = m_b - m_f;
        let var = (w_b as f64) * (w_f as f64) * diff * diff;
        if var > max_var {
            max_var = var;
            best = i;
        }
    }
    best
}

/// Thresholding (`mode`: 0=binary, 1=binary_inv, 2=trunc, 3=tozero, 4=tozero_inv, 5=otsu).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `len` samples; `out_thresh` is nullable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_threshold_v1(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    sample_bytes: usize,
    thresh: f32,
    maxval: f32,
    mode: i32,
    out_thresh: *mut f32,
) -> i32 {
    if len == 0 || !(0..=5).contains(&mode) {
        return -1;
    }
    const CHUNK: usize = 65_536;
    let rows = len.div_ceil(CHUNK);
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, len) }, unsafe { ffi_slice_mut(dst, len) }) else {
                return -1;
            };
            let thr_val = if mode == 5 {
                let threads = parallel_threads(rows, len, 131_072);
                let per = len.div_ceil(threads);
                let locals: Vec<std::sync::Mutex<[u32; 256]>> = (0..threads).map(|_| std::sync::Mutex::new([0u32; 256])).collect();
                parallel_for(threads, threads, |t| {
                    let st = t * per;
                    if st >= len { return; }
                    let en = (st + per).min(len);
                    let mut h0 = [0u32; 256];
                    let mut h1 = [0u32; 256];
                    let mut h2 = [0u32; 256];
                    let mut h3 = [0u32; 256];
                    let mut chunks = s[st..en].chunks_exact(4);
                    for c4 in &mut chunks {
                        h0[usize::from(c4[0])] += 1;
                        h1[usize::from(c4[1])] += 1;
                        h2[usize::from(c4[2])] += 1;
                        h3[usize::from(c4[3])] += 1;
                    }
                    for &v in chunks.remainder() {
                        h0[usize::from(v)] += 1;
                    }
                    for i in 0..256 {
                        h0[i] += h1[i] + h2[i] + h3[i];
                    }
                    if let Ok(mut g) = locals[t].lock() {
                        *g = h0;
                    }
                });
                let mut hist = [0u32; 256];
                for loc in locals {
                    if let Ok(g) = loc.lock() {
                        for (dst_c, &c) in hist.iter_mut().zip(g.iter()) {
                            *dst_c += c;
                        }
                    }
                }
                otsu_threshold(&hist, len) as u8
            } else {
                thresh.round().clamp(0.0, 255.0) as u8
            };
            let mv = maxval.round().clamp(0.0, 255.0) as u8;
            let eff_mode = if mode == 5 { 0 } else { mode };
            #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
            parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                let mut i = 0usize;
                #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                if eff_mode == 0 && use_avx2 {
                    #[target_feature(enable = "avx2")]
                    unsafe fn thresh_bin_avx2(sc: &[u8], dc: &mut [u8], thr: u8, mv: u8) -> usize {
                        use core::arch::x86_64::*;
                        let t_v = _mm256_set1_epi8(thr as i8);
                        let m_v = _mm256_set1_epi8(mv as i8);
                        let mut k = 0usize;
                        let sp = sc.as_ptr();
                        let dp = dc.as_mut_ptr();
                        while k + 32 <= sc.len() {
                            let v = unsafe { _mm256_loadu_si256(sp.add(k).cast()) };
                            let mx = _mm256_max_epu8(v, t_v);
                            let le_mask = _mm256_cmpeq_epi8(mx, t_v);
                            let out = _mm256_andnot_si256(le_mask, m_v);
                            unsafe { _mm256_storeu_si256(dp.add(k).cast(), out) };
                            k += 32;
                        }
                        k
                    }
                    i = unsafe { thresh_bin_avx2(sc, dc, thr_val, mv) };
                }
                for (&v, out) in sc[i..].iter().zip(dc[i..].iter_mut()) {
                    *out = match eff_mode {
                        0 => if v > thr_val { mv } else { 0 },
                        1 => if v > thr_val { 0 } else { mv },
                        2 => v.min(thr_val),
                        3 => if v > thr_val { v } else { 0 },
                        _ => if v > thr_val { 0 } else { v },
                    };
                }
            });
            if !out_thresh.is_null() {
                unsafe { *out_thresh = f32::from(thr_val); }
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), len) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), len) }) else {
                return -1;
            };
            let thr_val = if mode == 5 {
                let mut hist = vec![0u32; 65_536];
                for &v in s {
                    hist[usize::from(v)] += 1;
                }
                otsu_threshold(&hist, len) as u16
            } else {
                thresh.round().clamp(0.0, 65535.0) as u16
            };
            let mv = maxval.round().clamp(0.0, 65535.0) as u16;
            let eff_mode = if mode == 5 { 0 } else { mode };
            parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                    *out = match eff_mode {
                        0 => if v > thr_val { mv } else { 0 },
                        1 => if v > thr_val { 0 } else { mv },
                        2 => v.min(thr_val),
                        3 => if v > thr_val { v } else { 0 },
                        _ => if v > thr_val { 0 } else { v },
                    };
                }
            });
            if !out_thresh.is_null() {
                unsafe { *out_thresh = f32::from(thr_val); }
            }
            0
        }
        _ => -1,
    }
}

/// Produce `u8` mask (`255` if `lower[c] <= px[c] <= upper[c]` for all `c`, else `0`).
///
/// # Safety
/// `src` must be valid for `pixels * channels` samples, `dst` for `pixels` bytes, `lower`/`upper` for `channels` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_in_range_v1(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    channels: usize,
    sample_bytes: usize,
    lower: *const f32,
    upper: *const f32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) || pixels == 0 {
        return -1;
    }
    let Some(total) = pixels.checked_mul(channels) else {
        return -1;
    };
    let (Some(lo), Some(hi)) = (unsafe { ffi_slice(lower, channels) }, unsafe { ffi_slice(upper, channels) }) else {
        return -1;
    };
    let Some(d) = (unsafe { ffi_slice_mut(dst, pixels) }) else {
        return -1;
    };
    const CHUNK: usize = 65_536;
    let rows = pixels.div_ceil(CHUNK);
    match sample_bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, total) }) else { return -1; };
            let mut l8 = [0u8; 4];
            let mut h8 = [255u8; 4];
            for c in 0..channels {
                l8[c] = lo[c].ceil().clamp(0.0, 255.0) as u8;
                h8[c] = hi[c].floor().clamp(0.0, 255.0) as u8;
            }
            parallel_zip_rows(s, d, CHUNK * channels, CHUNK, rows, pixels, 65_536, |_, sc, dc| {
                for (px, out) in sc.chunks_exact(channels).zip(dc.iter_mut()) {
                    let ok = (0..channels).all(|c| px[c] >= l8[c] && px[c] <= h8[c]);
                    *out = if ok { 255 } else { 0 };
                }
            });
            0
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), total) }) else { return -1; };
            let mut l16 = [0u16; 4];
            let mut h16 = [65535u16; 4];
            for c in 0..channels {
                l16[c] = lo[c].ceil().clamp(0.0, 65535.0) as u16;
                h16[c] = hi[c].floor().clamp(0.0, 65535.0) as u16;
            }
            parallel_zip_rows(s, d, CHUNK * channels, CHUNK, rows, pixels, 65_536, |_, sc, dc| {
                for (px, out) in sc.chunks_exact(channels).zip(dc.iter_mut()) {
                    let ok = (0..channels).all(|c| px[c] >= l16[c] && px[c] <= h16[c]);
                    *out = if ok { 255 } else { 0 };
                }
            });
            0
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), total) }) else { return -1; };
            parallel_zip_rows(s, d, CHUNK * channels, CHUNK, rows, pixels, 65_536, |_, sc, dc| {
                for (px, out) in sc.chunks_exact(channels).zip(dc.iter_mut()) {
                    let ok = (0..channels).all(|c| px[c] >= lo[c] && px[c] <= hi[c]);
                    *out = if ok { 255 } else { 0 };
                }
            });
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn copy_masked_u8_avx2(ss: &[u8], ms: &[u8], dc: &mut [u8], cnt: usize, ch: usize) -> usize {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    unsafe {
        if ch == 1 {
            let zero = _mm256_setzero_si256();
            while i + 32 <= cnt {
                let m = _mm256_loadu_si256(ms.as_ptr().add(i).cast());
                let is_zero = _mm256_cmpeq_epi8(m, zero);
                let s = _mm256_loadu_si256(ss.as_ptr().add(i).cast());
                let d = _mm256_loadu_si256(dc.as_ptr().add(i).cast());
                _mm256_storeu_si256(dc.as_mut_ptr().add(i).cast(), _mm256_blendv_epi8(s, d, is_zero));
                i += 32;
            }
        } else if ch == 3 {
            let zero128 = _mm_setzero_si128();
            let all_ff = _mm_set1_epi8(-1);
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,
                5, 5, 6, 6, 6, 7, 7, 7, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            while i + 8 <= cnt {
                let m8 = _mm_loadl_epi64(ms.as_ptr().add(i).cast());
                let copy_m = _mm_andnot_si128(_mm_cmpeq_epi8(m8, zero128), all_ff);
                let broad = _mm256_broadcastq_epi64(copy_m);
                let exp = _mm256_shuffle_epi8(broad, shuf);
                let exp_lo = _mm256_castsi256_si128(exp);
                let exp_hi = _mm256_extracti128_si256::<1>(exp);

                let sp = ss.as_ptr().add(i * 3);
                let dp = dc.as_mut_ptr().add(i * 3);
                let s_lo = _mm_loadu_si128(sp.cast());
                let d_lo = _mm_loadu_si128(dp.cast());
                _mm_storeu_si128(dp.cast(), _mm_blendv_epi8(d_lo, s_lo, exp_lo));

                let s_hi = _mm_loadl_epi64(sp.add(16).cast());
                let d_hi = _mm_loadl_epi64(dp.add(16).cast());
                _mm_storel_epi64(dp.add(16).cast(), _mm_blendv_epi8(d_hi, s_hi, exp_hi));
                i += 8;
            }
        }
    }
    i
}

fn copy_masked_u8(src: &[u8], mask: &[u8], dst: &mut [u8], pixels: usize, ch: usize) {
    const CHUNK: usize = 65_536;
    let rows = pixels.div_ceil(CHUNK);
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    parallel_rows_mut(dst, CHUNK * ch, rows, pixels, 65_536, |r0, dc| {
        let start = r0 * CHUNK;
        let cnt = dc.len() / ch;
        let ms = &mask[start..start + cnt];
        let ss = &src[start * ch..(start + cnt) * ch];
        #[allow(unused_mut)]
        let mut i = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_avx2 && (ch == 1 || ch == 3) {
            i = unsafe { copy_masked_u8_avx2(ss, ms, dc, cnt, ch) };
        }
        for (k, &m) in ms[i..].iter().enumerate() {
            let idx = i + k;
            if m != 0 {
                dc[idx * ch..(idx + 1) * ch].copy_from_slice(&ss[idx * ch..(idx + 1) * ch]);
            }
        }
    });
}

fn copy_masked_typed<T: Copy + Send + Sync>(
    src: &[T],
    mask: &[u8],
    dst: &mut [T],
    pixels: usize,
    ch: usize,
) {
    const CHUNK: usize = 65_536;
    let rows = pixels.div_ceil(CHUNK);
    parallel_rows_mut(dst, CHUNK * ch, rows, pixels, 65_536, |r0, dc| {
        let start = r0 * CHUNK;
        let cnt = dc.len() / ch;
        let ms = &mask[start..start + cnt];
        let ss = &src[start * ch..(start + cnt) * ch];
        for (i, &m) in ms.iter().enumerate() {
            if m != 0 {
                dc[i * ch..(i + 1) * ch].copy_from_slice(&ss[i * ch..(i + 1) * ch]);
            }
        }
    });
}

/// Copy pixels from `src` into `dst` wherever `mask[i] != 0` (`u8`/`u16`/`f32`, `1/3/4`ch).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `pixels * channels` samples; `mask` for `pixels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_copy_masked_v1(
    src: *const u8,
    mask: *const u8,
    dst: *mut u8,
    pixels: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) || pixels == 0 {
        return -1;
    }
    let Some(total) = pixels.checked_mul(channels) else {
        return -1;
    };
    let Some(m) = (unsafe { ffi_slice(mask, pixels) }) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, total) }, unsafe { ffi_slice_mut(dst, total) }) else { return -1; };
            copy_masked_u8(s, m, d, pixels, channels);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), total) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), total) }) else { return -1; };
            copy_masked_typed(s, m, d, pixels, channels);
            0
        }
        4 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u32>(), total) }, unsafe { ffi_slice_mut(dst.cast::<u32>(), total) }) else { return -1; };
            copy_masked_typed(s, m, d, pixels, channels);
            0
        }
        _ => -1,
    }
}



