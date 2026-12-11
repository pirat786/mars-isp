use crate::parallel_rows_mut;
use super::{GeoSample, bilinear_sample};

fn build_area_spans(src_len: usize, dst_len: usize) -> Vec<(usize, usize, f32, f32)> {
    let scale = src_len as f32 / dst_len as f32;
    let inv_scale = 1.0 / scale;
    (0..dst_len)
        .map(|i| {
            let start = i as f32 * scale;
            let end = ((i + 1) as f32 * scale).min(src_len as f32);
            let s0 = (start.floor() as usize).min(src_len - 1);
            let s1 = (end.ceil() as usize).min(src_len).max(s0 + 1);
            if s1 - s0 == 1 {
                (s0, s1, 1.0, 1.0)
            } else {
                let w_first = ((s0 + 1) as f32 - start).clamp(0.0, 1.0) * inv_scale;
                let w_last = (end - (s1 - 1) as f32).clamp(0.0, 1.0) * inv_scale;
                (s0, s1, w_first, w_last)
            }
        })
        .collect()
}

fn build_area_spans_q12(src_len: usize, dst_len: usize) -> Vec<(usize, usize, u32, u32, u32)> {
    let scale = src_len as f32 / dst_len as f32;
    let inv_scale = 1.0 / scale;
    (0..dst_len)
        .map(|i| {
            let start = i as f32 * scale;
            let end = ((i + 1) as f32 * scale).min(src_len as f32);
            let s0 = (start.floor() as usize).min(src_len - 1);
            let s1 = (end.ceil() as usize).min(src_len).max(s0 + 1);
            if s1 - s0 == 1 {
                (s0, s1, 4096, 0, 0)
            } else {
                let w_first = (((s0 + 1) as f32 - start).clamp(0.0, 1.0) * inv_scale * 4096.0).round() as u32;
                let w_mid = (inv_scale * 4096.0).round() as u32;
                let mid_cnt = (s1 - s0 - 2) as u32;
                let used = w_first + mid_cnt * w_mid;
                if used <= 4096 {
                    (s0, s1, w_first, w_mid, 4096 - used)
                } else {
                    let wf = w_first.min(4096);
                    let wm = if mid_cnt > 0 { (4096 - wf) / mid_cnt } else { 0 };
                    let wl = 4096 - wf - mid_cnt * wm;
                    (s0, s1, wf, wm, wl)
                }
            }
        })
        .collect()
}

fn resize_u8_fast(
    src: &[u8],
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dw: usize,
    dh: usize,
    ch: usize,
    area: bool,
) {
    let d_row = dw * ch;
    let d_pixels = dw * dh;
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let use_area = area && dw <= sw && dh <= sh && (scale_x > 1.05 || scale_y > 1.05);

    if use_area && sw == dw * 2 && sh == dh * 2 {
        let s_row = sw * ch;
        parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let sy = (y0 + dy) * 2;
                let r0 = &src[sy * s_row..(sy + 1) * s_row];
                let r1 = &src[(sy + 1) * s_row..(sy + 2) * s_row];
                if ch == 3 || ch == 4 {
                    for x in 0..dw {
                        let sx = x * ch * 2;
                        let dx = x * ch;
                        for c in 0..ch {
                            let s = u32::from(r0[sx + c])
                                + u32::from(r0[sx + ch + c])
                                + u32::from(r1[sx + c])
                                + u32::from(r1[sx + ch + c]);
                            dr[dx + c] = ((s + 2) >> 2) as u8;
                        }
                    }
                } else {
                    for x in 0..dw {
                        let sx = x * 2;
                        let s = u32::from(r0[sx])
                            + u32::from(r0[sx + 1])
                            + u32::from(r1[sx])
                            + u32::from(r1[sx + 1]);
                        dr[x] = ((s + 2) >> 2) as u8;
                    }
                }
            }
        });
        return;
    }

    if use_area {
        let x_spans = build_area_spans_q12(sw, dw);
        let y_spans = build_area_spans_q12(sh, dh);
        let s_row = sw * ch;
        parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
            let mut row_acc = vec![0u32; d_row];
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let (sy0, sy1, wy_first, wy_mid, wy_last) = y_spans[y0 + dy];
                row_acc.fill(0);
                for sy in sy0..sy1 {
                    let wy = if sy == sy0 {
                        wy_first
                    } else if sy + 1 == sy1 {
                        wy_last
                    } else {
                        wy_mid
                    };
                    if wy == 0 {
                        continue;
                    }
                    let srow = &src[sy * s_row..(sy + 1) * s_row];
                    unsafe {
                        let sp = srow.as_ptr();
                        let ap = row_acc.as_mut_ptr();
                        if ch == 3 {
                            for (x, &(sx0, sx1, wx_first, wx_mid, wx_last)) in x_spans.iter().enumerate() {
                                let dp = ap.add(x * 3);
                                let p0 = sp.add(sx0 * 3);
                                if sx1 - sx0 == 1 {
                                    *dp += ((u32::from(*p0) * 4096 + 8) >> 4) * wy;
                                    *dp.add(1) += ((u32::from(*p0.add(1)) * 4096 + 8) >> 4) * wy;
                                    *dp.add(2) += ((u32::from(*p0.add(2)) * 4096 + 8) >> 4) * wy;
                                } else {
                                    let mut h0 = u32::from(*p0) * wx_first;
                                    let mut h1 = u32::from(*p0.add(1)) * wx_first;
                                    let mut h2 = u32::from(*p0.add(2)) * wx_first;
                                    let mut m0 = 0u32;
                                    let mut m1 = 0u32;
                                    let mut m2 = 0u32;
                                    for sx in (sx0 + 1)..(sx1 - 1) {
                                        let pm = sp.add(sx * 3);
                                        m0 += u32::from(*pm);
                                        m1 += u32::from(*pm.add(1));
                                        m2 += u32::from(*pm.add(2));
                                    }
                                    let pl = sp.add((sx1 - 1) * 3);
                                    h0 += m0 * wx_mid + u32::from(*pl) * wx_last;
                                    h1 += m1 * wx_mid + u32::from(*pl.add(1)) * wx_last;
                                    h2 += m2 * wx_mid + u32::from(*pl.add(2)) * wx_last;
                                    *dp += ((h0 + 8) >> 4) * wy;
                                    *dp.add(1) += ((h1 + 8) >> 4) * wy;
                                    *dp.add(2) += ((h2 + 8) >> 4) * wy;
                                }
                            }
                        } else if ch == 4 {
                            for (x, &(sx0, sx1, wx_first, wx_mid, wx_last)) in x_spans.iter().enumerate() {
                                let dp = ap.add(x * 4);
                                let p0 = sp.add(sx0 * 4);
                                if sx1 - sx0 == 1 {
                                    for c in 0..4 {
                                        *dp.add(c) += ((u32::from(*p0.add(c)) * 4096 + 8) >> 4) * wy;
                                    }
                                } else {
                                    let mut h = [0u32; 4];
                                    let mut m = [0u32; 4];
                                    for c in 0..4 {
                                        h[c] = u32::from(*p0.add(c)) * wx_first;
                                    }
                                    for sx in (sx0 + 1)..(sx1 - 1) {
                                        let pm = sp.add(sx * 4);
                                        for c in 0..4 {
                                            m[c] += u32::from(*pm.add(c));
                                        }
                                    }
                                    let pl = sp.add((sx1 - 1) * 4);
                                    for c in 0..4 {
                                        h[c] += m[c] * wx_mid + u32::from(*pl.add(c)) * wx_last;
                                        *dp.add(c) += ((h[c] + 8) >> 4) * wy;
                                    }
                                }
                            }
                        } else {
                            for (x, &(sx0, sx1, wx_first, wx_mid, wx_last)) in x_spans.iter().enumerate() {
                                let hx = if sx1 - sx0 == 1 {
                                    u32::from(*sp.add(sx0)) * 4096
                                } else {
                                    let mut m = 0u32;
                                    for sx in (sx0 + 1)..(sx1 - 1) {
                                        m += u32::from(*sp.add(sx));
                                    }
                                    u32::from(*sp.add(sx0)) * wx_first
                                        + m * wx_mid
                                        + u32::from(*sp.add(sx1 - 1)) * wx_last
                                };
                                *ap.add(x) += ((hx + 8) >> 4) * wy;
                            }
                        }
                    }
                }
                for (d_px, &acc_v) in dr.iter_mut().zip(row_acc.iter()) {
                    *d_px = ((acc_v + (1 << 19)) >> 20).min(255) as u8;
                }
            }
        });
    } else {
        let x_tabs: Vec<(usize, usize, u32, u32)> = (0..dw)
            .map(|x| {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = fx as usize;
                let x1 = if x0 + 1 < sw { x0 + 1 } else { x0 };
                let tx = ((fx - x0 as f32) * 256.0 + 0.5) as u32;
                (x0 * ch, x1 * ch, 256 - tx, tx)
            })
            .collect();
        parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let fy = (((y0 + dy) as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
                let y_idx = fy as usize;
                let y1 = if y_idx + 1 < sh { y_idx + 1 } else { y_idx };
                let ty = ((fy - y_idx as f32) * 256.0 + 0.5) as i32;
                let r0 = y_idx * sw * ch;
                let r1 = y1 * sw * ch;
                unsafe {
                    if ch == 3 || ch == 4 {
                        let p0_base = src.as_ptr().add(r0);
                        let p1_base = src.as_ptr().add(r1);
                        let dp_base = dr.as_mut_ptr();
                        for (x, &(xo0, xo1, _ix, tx)) in x_tabs.iter().enumerate() {
                            let tx_i = tx as i32;
                            let p00 = p0_base.add(xo0);
                            let p10 = p0_base.add(xo1);
                            let p01 = p1_base.add(xo0);
                            let p11 = p1_base.add(xo1);
                            let dp = dp_base.add(x * ch);

                            for c in 0..ch {
                                let a = (i32::from(*p00.add(c)) << 8)
                                    + (i32::from(*p10.add(c)) - i32::from(*p00.add(c))) * tx_i;
                                let b = (i32::from(*p01.add(c)) << 8)
                                    + (i32::from(*p11.add(c)) - i32::from(*p01.add(c))) * tx_i;
                                *dp.add(c) = ((a + ((b - a) * ty >> 8) + 128) >> 8) as u8;
                            }
                        }
                    } else {
                        let p0_base = src.as_ptr().add(r0);
                        let p1_base = src.as_ptr().add(r1);
                        let dp_base = dr.as_mut_ptr();
                        for (x, &(xo0, xo1, _ix, tx)) in x_tabs.iter().enumerate() {
                            let tx_i = tx as i32;
                            let a = (i32::from(*p0_base.add(xo0)) << 8)
                                + (i32::from(*p0_base.add(xo1)) - i32::from(*p0_base.add(xo0))) * tx_i;
                            let b = (i32::from(*p1_base.add(xo0)) << 8)
                                + (i32::from(*p1_base.add(xo1)) - i32::from(*p1_base.add(xo0))) * tx_i;
                            *dp_base.add(x) = ((a + ((b - a) * ty >> 8) + 128) >> 8) as u8;
                        }
                    }
                }
            }
        });
    }
}

fn resize_typed<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    dst: &mut [T],
    dw: usize,
    dh: usize,
    ch: usize,
    area: bool,
) {
    let d_row = dw * ch;
    let d_pixels = dw * dh;
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let use_area = area && dw <= sw && dh <= sh && (scale_x > 1.05 || scale_y > 1.05);

    let x_spans = if use_area { build_area_spans(sw, dw) } else { Vec::new() };
    let y_spans = if use_area { build_area_spans(sh, dh) } else { Vec::new() };
    let inv_sx = 1.0 / scale_x;
    let inv_sy = 1.0 / scale_y;

    parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
        if use_area {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let (sy0, sy1, wy_first, wy_last) = y_spans[y0 + dy];
                for (x, &(sx0, sx1, wx_first, wx_last)) in x_spans.iter().enumerate() {
                    let mut acc = [0.0f32; 4];
                    for sy in sy0..sy1 {
                        let wy = if sy == sy0 {
                            wy_first
                        } else if sy + 1 == sy1 {
                            wy_last
                        } else {
                            inv_sy
                        };
                        let rbase = sy * sw * ch;
                        for sx in sx0..sx1 {
                            let wx = if sx == sx0 {
                                wx_first
                            } else if sx + 1 == sx1 {
                                wx_last
                            } else {
                                inv_sx
                            };
                            let w = wx * wy;
                            let idx = rbase + sx * ch;
                            for c in 0..ch {
                                acc[c] += src[idx + c].to_f32() * w;
                            }
                        }
                    }
                    for c in 0..ch {
                        dr[x * ch + c] = T::from_f32(acc[c]);
                    }
                }
            }
        } else {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let fy = ((y0 + dy) as f32 + 0.5) * scale_y - 0.5;
                let fy_c = fy.clamp(0.0, (sh - 1) as f32);
                for x in 0..dw {
                    let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                    bilinear_sample(src, sw, sh, ch, fx, fy_c, &mut dr[x * ch..(x + 1) * ch]);
                }
            }
        }
    });
}

/// Multi-threaded image resize (`mode=0` bilinear, `mode=1` area downsample) for `u8`/`u16` 1ch/3ch.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_resize_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    channels: usize,
    sample_bytes: usize,
    mode: i32,
) -> i32 {
    if src.is_null() || dst.is_null() || sw == 0 || sh == 0 || dw == 0 || dh == 0
        || (channels != 1 && channels != 3 && channels != 4)
    {
        return -1;
    }
    let Some(s_samples) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let Some(d_samples) = dw.checked_mul(dh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let area = mode == 1;
    match sample_bytes {
        1 if s_samples <= isize::MAX as usize && d_samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, d_samples) };
            resize_u8_fast(s, sw, sh, d, dw, dh, channels, area);
            0
        }
        2 if s_samples <= isize::MAX as usize / 2 && d_samples <= isize::MAX as usize / 2
            && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), d_samples) };
            resize_typed(s, sw, sh, d, dw, dh, channels, area);
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn row_sad_avx2(a: &[u8], b: &[u8], len: usize) -> u64 {
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            let va = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
        }
        i += 32;
    }
    let mut lanes = [0u64; 4];
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc) };
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for k in i..len {
        sum += u64::from(a[k].abs_diff(b[k]));
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn row_sad_neon(a: &[u8], b: &[u8], len: usize) -> u64 {
    use core::arch::aarch64::*;
    let mut acc = unsafe { vdupq_n_u64(0) };
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let va = vld1q_u8(a.as_ptr().add(i));
            let vb = vld1q_u8(b.as_ptr().add(i));
            let diff = vabdq_u8(va, vb);
            let s16 = vpaddlq_u8(diff);
            let s32 = vpaddlq_u16(s16);
            acc = vpadalq_u32(acc, s32);
        }
        i += 16;
    }
    let mut sum = unsafe { vgetq_lane_u64::<0>(acc) + vgetq_lane_u64::<1>(acc) };
    for k in i..len {
        sum += u64::from(a[k].abs_diff(b[k]));
    }
    sum
}

#[inline(always)]
fn row_sad_u8(a: &[u8], b: &[u8], len: usize, use_avx2: bool) -> u64 {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if use_avx2 && len >= 32 {
        return unsafe { row_sad_avx2(a, b, len) };
    }
    #[cfg(target_arch = "aarch64")]
    if len >= 16 {
        let _ = use_avx2;
        return unsafe { row_sad_neon(a, b, len) };
    }
    let _ = use_avx2;
    let mut sum = 0u64;
    for k in 0..len {
        sum += u64::from(a[k].abs_diff(b[k]));
    }
    sum
}

/// Coarse-to-fine SAD overlap aligner for two `u8` frames (1ch or 3ch), ported from `corestitch`.
/// Returns `(dx, dy, confidence)` in `out_*`.
///
/// # Safety
/// `a` and `b` must be valid for their dimensions; `out_dx`, `out_dy`, `out_conf` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_align_sad_v1(
    a: *const u8,
    aw: usize,
    ah: usize,
    b: *const u8,
    bw: usize,
    bh: usize,
    channels: usize,
    min_overlap_x: usize,
    max_overlap_x: usize,
    max_dy: i32,
    stride_step: usize,
    out_dx: *mut i32,
    out_dy: *mut i32,
    out_conf: *mut f32,
) -> i32 {
    if a.is_null() || b.is_null() || out_dx.is_null() || out_dy.is_null() || out_conf.is_null()
        || aw == 0 || ah == 0 || bw == 0 || bh == 0 || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let a_slice = unsafe { core::slice::from_raw_parts(a, aw * ah * channels) };
    let b_slice = unsafe { core::slice::from_raw_parts(b, bw * bh * channels) };
    let max_ov = max_overlap_x.min(aw).min(bw);
    let min_ov = min_overlap_x.max(1).min(max_ov);
    let step = stride_step.max(1);
    let dy_lim = max_dy.max(0);
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let use_avx2 = false;

    let eval_sad = |ov: usize, dy: i32| -> f32 {
        let ax0 = aw - ov;
        let y_start = 0i32.max(-dy) as usize;
        let y_end = (ah as i32).min(bh as i32 - dy).max(0) as usize;
        if y_end <= y_start {
            return f32::INFINITY;
        }
        let mut sum = 0u64;
        let mut cnt = 0u64;
        if step == 1 {
            let row_bytes = ov * channels;
            for y in y_start..y_end {
                let by = (y as i32 + dy) as usize;
                let ar = &a_slice[(y * aw + ax0) * channels..];
                let br = &b_slice[(by * bw) * channels..];
                sum += row_sad_u8(ar, br, row_bytes, use_avx2);
                cnt += row_bytes as u64;
            }
        } else {
            for y in (y_start..y_end).step_by(step) {
                let by = (y as i32 + dy) as usize;
                let ar = &a_slice[(y * aw + ax0) * channels..];
                let br = &b_slice[(by * bw) * channels..];
                for x in (0..ov).step_by(step) {
                    let o = x * channels;
                    for c in 0..channels {
                        sum += u64::from(ar[o + c].abs_diff(br[o + c]));
                    }
                    cnt += channels as u64;
                }
            }
        }
        if cnt == 0 { f32::INFINITY } else { sum as f32 / cnt as f32 }
    };

    let eval_candidates = |cands: &[(usize, i32)]| -> (usize, i32, f32) {
        #[cfg(not(target_os = "android"))]
        let threads = crate::resolve_max_threads().min(cands.len()).max(1);
        #[cfg(target_os = "android")]
        let threads = 1usize;
        if threads > 1 && cands.len() >= 16 {
            let chunk = cands.len().div_ceil(threads);
            let parts: Vec<(usize, usize, i32, f32)> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for (t_idx, sub) in cands.chunks(chunk).enumerate() {
                    let base = t_idx * chunk;
                    handles.push(scope.spawn(move || {
                        let mut b_idx = usize::MAX;
                        let mut b_ov = min_ov;
                        let mut b_dy = 0i32;
                        let mut b_sad = f32::INFINITY;
                        for (i, &(ov, dy)) in sub.iter().enumerate() {
                            let s = eval_sad(ov, dy);
                            if s < b_sad {
                                b_sad = s;
                                b_ov = ov;
                                b_dy = dy;
                                b_idx = base + i;
                            }
                        }
                        (b_idx, b_ov, b_dy, b_sad)
                    }));
                }
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            let mut best = (usize::MAX, min_ov, 0i32, f32::INFINITY);
            for cand in parts {
                if cand.3 < best.3 || (cand.3 == best.3 && cand.0 < best.0) {
                    best = cand;
                }
            }
            (best.1, best.2, best.3)
        } else {
            let mut b_ov = min_ov;
            let mut b_dy = 0i32;
            let mut b_sad = f32::INFINITY;
            for &(ov, dy) in cands {
                let s = eval_sad(ov, dy);
                if s < b_sad {
                    b_sad = s;
                    b_ov = ov;
                    b_dy = dy;
                }
            }
            (b_ov, b_dy, b_sad)
        }
    };

    let coarse_step = if max_ov - min_ov > 48 { 4 } else { 1 };
    let mut coarse_cands = Vec::new();
    for ov in (min_ov..=max_ov).step_by(coarse_step) {
        for dy in -dy_lim..=dy_lim {
            coarse_cands.push((ov, dy));
        }
    }
    let (mut best_ov, mut best_dy, mut best_sad) = eval_candidates(&coarse_cands);
    if coarse_step > 1 {
        let lo = best_ov.saturating_sub(coarse_step).max(min_ov);
        let hi = (best_ov + coarse_step).min(max_ov);
        let mut fine_cands = Vec::new();
        for ov in lo..=hi {
            for dy in -dy_lim..=dy_lim {
                fine_cands.push((ov, dy));
            }
        }
        (best_ov, best_dy, best_sad) = eval_candidates(&fine_cands);
    }
    let conf = if best_sad.is_finite() { (1.0 - best_sad / 255.0).clamp(0.0, 1.0) } else { 0.0 };
    unsafe {
        *out_dx = (aw - best_ov) as i32;
        *out_dy = best_dy;
        *out_conf = conf;
    }
    0
}

/// Horizontal feather blend (`cosine != 0` uses cosine ramp, else linear) of `left` and `right` `u8` strips into `dst`.
///
/// # Safety
/// `left`, `right`, and `dst` must be valid for their dimensions; `dst` must be `dw * dh * channels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_blend_feather_v1(
    left: *const u8,
    lw: usize,
    lh: usize,
    right: *const u8,
    rw: usize,
    rh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    dx: usize,
    dy: i32,
    channels: usize,
    cosine: i32,
) -> i32 {
    if left.is_null() || right.is_null() || dst.is_null()
        || lw == 0 || lh == 0 || rw == 0 || rh == 0 || dw == 0 || dh == 0
        || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let l_slice = unsafe { core::slice::from_raw_parts(left, lw * lh * channels) };
    let r_slice = unsafe { core::slice::from_raw_parts(right, rw * rh * channels) };
    let d_slice = unsafe { core::slice::from_raw_parts_mut(dst, dw * dh * channels) };

    let overlap = lw.saturating_sub(dx).min(rw);
    let mut weights_q12: Vec<u16> = Vec::with_capacity(overlap);
    for i in 0..overlap {
        let t = (i as f32 + 0.5) / overlap.max(1) as f32;
        let w = if cosine != 0 {
            0.5 * (1.0 - (std::f32::consts::PI * t).cos())
        } else {
            t
        };
        weights_q12.push((w * 4096.0).round().clamp(0.0, 4096.0) as u16);
    }

    let d_stride = dw * channels;
    let l_copy_len = lw.min(dw) * channels;
    let max_rx = rw.min(dw.saturating_sub(dx));
    crate::parallel_rows_mut(d_slice, d_stride, dh, dw * dh, 65_536, |y0, d_chunk| {
        for (row_off, d_row) in d_chunk.chunks_exact_mut(d_stride).enumerate() {
            let oy = y0 + row_off;
            if oy < lh {
                d_row[..l_copy_len].copy_from_slice(&l_slice[oy * lw * channels..oy * lw * channels + l_copy_len]);
                if l_copy_len < d_stride {
                    d_row[l_copy_len..].fill(0);
                }
            } else {
                d_row.fill(0);
            }
            let ry_i = oy as i32 - dy;
            if ry_i < 0 || ry_i >= rh as i32 || max_rx == 0 {
                continue;
            }
            let r_row = &r_slice[ry_i as usize * rw * channels..(ry_i as usize + 1) * rw * channels];
            let ov_end = if oy < lh { overlap.min(max_rx) } else { 0 };
            for rx in 0..ov_end {
                let w = u32::from(weights_q12[rx]);
                let iw = 4096 - w;
                let d_off = (dx + rx) * channels;
                let r_off = rx * channels;
                for c in 0..channels {
                    let lv = u32::from(d_row[d_off + c]);
                    let rv = u32::from(r_row[r_off + c]);
                    d_row[d_off + c] = ((lv * iw + rv * w + 2048) >> 12) as u8;
                }
            }
            if ov_end < max_rx {
                let d_start = (dx + ov_end) * channels;
                let d_end = (dx + max_rx) * channels;
                let r_start = ov_end * channels;
                let r_end = max_rx * channels;
                d_row[d_start..d_end].copy_from_slice(&r_row[r_start..r_end]);
            }
        }
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_fractional_area_and_rgba() {
        let mut src = vec![0u8; 10 * 10 * 4];
        for y in 0..10 {
            for x in 0..10 {
                let i = (y * 10 + x) * 4;
                src[i] = 100;
                src[i + 1] = 150;
                src[i + 2] = 200;
                src[i + 3] = 250;
            }
        }
        let mut dst = vec![0u8; 3 * 3 * 4];
        let rc = unsafe { mars_isp_resize_v1(src.as_ptr(), 10, 10, dst.as_mut_ptr(), 3, 3, 4, 1, 1) };
        assert_eq!(rc, 0);
        for px in dst.chunks_exact(4) {
            assert!((px[0] as i32 - 100).abs() <= 1);
            assert!((px[1] as i32 - 150).abs() <= 1);
            assert!((px[2] as i32 - 200).abs() <= 1);
            assert!((px[3] as i32 - 250).abs() <= 1);
        }
    }
}

