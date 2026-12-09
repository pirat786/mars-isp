#![cfg_attr(target_os = "android", no_std)]

#[cfg(target_os = "android")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod aravis;

mod bayer;
#[cfg(not(target_os = "android"))]
mod png;

#[cfg(not(target_os = "android"))]
mod demosaic_hq;
#[cfg(not(target_os = "android"))]
pub use demosaic_hq::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

#[cfg(not(target_os = "android"))]
mod post;

#[cfg(not(target_os = "android"))]
mod geometry;
#[cfg(not(target_os = "android"))]
pub use geometry::{
    mars_isp_align_sad_v1, mars_isp_blend_feather_v1, mars_isp_polar_unwrap_v1,
    mars_isp_remap_v1, mars_isp_resize_v1, mars_isp_rotate_v1,
};

#[cfg(not(target_os = "android"))]
mod raw_extra;

#[cfg(not(target_os = "android"))]
mod filters;
#[cfg(not(target_os = "android"))]
pub use filters::{
    mars_isp_gaussian_blur_v1, mars_isp_morph_v1, mars_isp_noise_sigma_v1,
    mars_isp_richardson_lucy_v1, mars_isp_sobel_v1, mars_isp_temporal_denoise_bgra_v1,
};
#[cfg(not(target_os = "android"))]
pub use raw_extra::{
    mars_isp_black_level_v1, mars_isp_denoise_bayer_v1, mars_isp_estimate_cfa_black_v1,
    mars_isp_hotpix_cfa_v1, mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1,
};

/// Return the native library ABI version (currently 3).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_abi_version() -> u32 {
    3
}

#[cfg(target_arch = "aarch64")]
mod neon;

#[inline(always)]
pub(crate) fn median9_f32(mut v: [f32; 9]) -> f32 {
    #[inline(always)]
    fn cs(v: &mut [f32; 9], a: usize, b: usize) {
        let lo = v[a].min(v[b]);
        let hi = v[a].max(v[b]);
        v[a] = lo;
        v[b] = hi;
    }
    cs(&mut v, 0, 1); cs(&mut v, 3, 4); cs(&mut v, 6, 7);
    cs(&mut v, 1, 2); cs(&mut v, 4, 5); cs(&mut v, 7, 8);
    cs(&mut v, 0, 1); cs(&mut v, 3, 4); cs(&mut v, 6, 7);
    cs(&mut v, 0, 3); cs(&mut v, 3, 6); cs(&mut v, 0, 3);
    cs(&mut v, 1, 4); cs(&mut v, 4, 7); cs(&mut v, 1, 4);
    cs(&mut v, 2, 5); cs(&mut v, 5, 8); cs(&mut v, 2, 5);
    cs(&mut v, 1, 3); cs(&mut v, 5, 7);
    cs(&mut v, 2, 6); cs(&mut v, 4, 6); cs(&mut v, 2, 4);
    v[4]
}

pub(crate) fn parallel_threads(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = (rows, pixels, min_pixels);
        return 1;
    }
    #[cfg(not(target_os = "android"))]
    {
        if rows < 128 || pixels < min_pixels {
            return 1;
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(rows)
    }
}

pub(crate) fn parallel_rows_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    buf: &mut [T],
    row_elems: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && row_elems > 0 {
        let rows_per = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, chunk) in buf.chunks_mut(rows_per * row_elems).enumerate() {
                let y0 = t_idx * rows_per;
                let f_ref = &f;
                scope.spawn(move || f_ref(y0, chunk));
            }
        });
    } else {
        f(0, buf);
    }
}

pub(crate) fn parallel_zip_rows<S: Sync, D: Send, F: Fn(usize, &[S], &mut [D]) + Sync>(
    src: &[S],
    dst: &mut [D],
    src_row: usize,
    dst_row: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && src_row > 0 && dst_row > 0 {
        let rows_per = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, (sc, dc)) in src
                .chunks(rows_per * src_row)
                .zip(dst.chunks_mut(rows_per * dst_row))
                .enumerate()
            {
                let y0 = t_idx * rows_per;
                let f_ref = &f;
                scope.spawn(move || f_ref(y0, sc, dc));
            }
        });
    } else {
        f(0, src, dst);
    }
}

#[inline(always)]
unsafe fn apply_isp_chunk(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: &[i16; 9],
    wb: &[[u8; 256]; 3],
    tone: &[u8; 256],
) {
    #[cfg(target_arch = "aarch64")]
    let processed = unsafe { neon::apply(src, dst, pixels, matrix, wb, tone) };
    #[cfg(not(target_arch = "aarch64"))]
    let processed = 0;

    let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = matrix.map(i32::from);
    let wb0 = &wb[0];
    let wb1 = &wb[1];
    let wb2 = &wb[2];

    for i in processed..pixels {
        unsafe {
            let input = src.add(3 * i);
            let output = dst.add(3 * i);
            let r = i32::from(wb0[usize::from(*input)]);
            let g = i32::from(wb1[usize::from(*input.add(1))]);
            let b = i32::from(wb2[usize::from(*input.add(2))]);
            let c0 = ((r * m0 + g * m1 + b * m2 + 512) >> 10).clamp(0, 255) as usize;
            let c1 = ((r * m3 + g * m4 + b * m5 + 512) >> 10).clamp(0, 255) as usize;
            let c2 = ((r * m6 + g * m7 + b * m8 + 512) >> 10).clamp(0, 255) as usize;
            *output = tone[c0];
            *output.add(1) = tone[c1];
            *output.add(2) = tone[c2];
        }
    }
}

/// Apply three channel-major WB tables, a row-major Q10 matrix and a tone table.
///
/// # Safety
/// `src` and `dst` must be valid for `pixels * 3` bytes and either identical
/// or disjoint. `matrix`, `wb` and `tone` must point to immutable arrays of
/// 9, 768 and 256 elements, disjoint from the destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_isp_apply_v1(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) {
    if pixels == 0
        || src.is_null()
        || dst.is_null()
        || matrix.is_null()
        || wb.is_null()
        || tone.is_null()
    {
        return;
    }
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    #[cfg(not(target_os = "android"))]
    {
        let n_threads = parallel_threads(pixels, pixels, 262_144);
        if n_threads > 1 {
            let src_base = src as usize;
            let dst_base = dst as usize;
            let chunk = pixels.div_ceil(n_threads);
            std::thread::scope(|s| {
                for t in 0..n_threads {
                    let start = t * chunk;
                    if start >= pixels {
                        break;
                    }
                    let count = (pixels - start).min(chunk);
                    let s_ptr = src_base + start * 3;
                    let d_ptr = dst_base + start * 3;
                    s.spawn(move || unsafe {
                        apply_isp_chunk(s_ptr as *const u8, d_ptr as *mut u8, count, matrix, wb, tone);
                    });
                }
            });
            return;
        }
    }
    unsafe { apply_isp_chunk(src, dst, pixels, matrix, wb, tone) };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_isp_pixel(
    px: [u8; 3],
    m: &[i32; 9],
    wb: &[[u8; 256]; 3],
    tone: &[u8; 256],
) -> [u8; 3] {
    let r = i32::from(wb[0][usize::from(px[0])]);
    let g = i32::from(wb[1][usize::from(px[1])]);
    let b = i32::from(wb[2][usize::from(px[2])]);
    let c0 = ((r * m[0] + g * m[1] + b * m[2] + 512) >> 10).clamp(0, 255) as usize;
    let c1 = ((r * m[3] + g * m[4] + b * m[5] + 512) >> 10).clamp(0, 255) as usize;
    let c2 = ((r * m[6] + g * m[7] + b * m[8] + 512) >> 10).clamp(0, 255) as usize;
    [tone[c0], tone[c1], tone[c2]]
}

/// Apply WB, Q10 matrix, tone LUT and optional horizontal/vertical flip in one pass.
///
/// # Safety
/// `src` and `dst` must be valid for `width * height * 3` bytes and either identical
/// or disjoint. `matrix`, `wb` and `tone` must be valid, non-null and disjoint from `dst`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_apply_flipped_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    hflip: i32,
    vflip: i32,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) -> i32 {
    if src.is_null() || dst.is_null() || matrix.is_null() || wb.is_null() || tone.is_null() {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return 0;
    }
    let Some(bytes) = pixels.checked_mul(3) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    if hflip == 0 && vflip == 0 {
        unsafe { call_camera_isp_apply_v1(src, dst, pixels, matrix, wb, tone) };
        return 0;
    }
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    let m = matrix.map(i32::from);
    let hf = hflip != 0;
    let vf = vflip != 0;

    if core::ptr::eq(src, dst) {
        let buf = unsafe { core::slice::from_raw_parts_mut(dst, bytes) };
        if hf && vf {
            let half = pixels / 2;
            for i in 0..half {
                let j = pixels - 1 - i;
                let a = [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]];
                let b = [buf[j * 3], buf[j * 3 + 1], buf[j * 3 + 2]];
                let oa = apply_isp_pixel(b, &m, wb, tone);
                let ob = apply_isp_pixel(a, &m, wb, tone);
                buf[i * 3..i * 3 + 3].copy_from_slice(&oa);
                buf[j * 3..j * 3 + 3].copy_from_slice(&ob);
            }
            if pixels % 2 == 1 {
                let i = half;
                let a = [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]];
                let oa = apply_isp_pixel(a, &m, wb, tone);
                buf[i * 3..i * 3 + 3].copy_from_slice(&oa);
            }
        } else if vf {
            let row_bytes = width * 3;
            for y in 0..height / 2 {
                let my = height - 1 - y;
                let (top, bot) = buf.split_at_mut(my * row_bytes);
                let r1 = &mut top[y * row_bytes..(y + 1) * row_bytes];
                let r2 = &mut bot[..row_bytes];
                for x in 0..width {
                    let o = x * 3;
                    let a = [r1[o], r1[o + 1], r1[o + 2]];
                    let b = [r2[o], r2[o + 1], r2[o + 2]];
                    let oa = apply_isp_pixel(b, &m, wb, tone);
                    let ob = apply_isp_pixel(a, &m, wb, tone);
                    r1[o..o + 3].copy_from_slice(&oa);
                    r2[o..o + 3].copy_from_slice(&ob);
                }
            }
            if height % 2 == 1 {
                let y = height / 2;
                let r = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..width {
                    let o = x * 3;
                    let a = [r[o], r[o + 1], r[o + 2]];
                    let oa = apply_isp_pixel(a, &m, wb, tone);
                    r[o..o + 3].copy_from_slice(&oa);
                }
            }
        } else {
            // hflip only, in-place
            let row_bytes = width * 3;
            for row in buf.chunks_exact_mut(row_bytes) {
                for x in 0..width / 2 {
                    let mx = width - 1 - x;
                    let o1 = x * 3;
                    let o2 = mx * 3;
                    let a = [row[o1], row[o1 + 1], row[o1 + 2]];
                    let b = [row[o2], row[o2 + 1], row[o2 + 2]];
                    let oa = apply_isp_pixel(b, &m, wb, tone);
                    let ob = apply_isp_pixel(a, &m, wb, tone);
                    row[o1..o1 + 3].copy_from_slice(&oa);
                    row[o2..o2 + 3].copy_from_slice(&ob);
                }
                if width % 2 == 1 {
                    let o = (width / 2) * 3;
                    let a = [row[o], row[o + 1], row[o + 2]];
                    let oa = apply_isp_pixel(a, &m, wb, tone);
                    row[o..o + 3].copy_from_slice(&oa);
                }
            }
        }
        return 0;
    }

    let src_slice = unsafe { core::slice::from_raw_parts(src, bytes) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, bytes) };
    let row_bytes = width * 3;

    let process_rows = |dst_rows: &mut [u8], y_start: usize| {
        for (dy, dst_row) in dst_rows.chunks_exact_mut(row_bytes).enumerate() {
            let y = y_start + dy;
            let sy = if vf { height - 1 - y } else { y };
            let src_row = &src_slice[sy * row_bytes..(sy + 1) * row_bytes];
            if hf {
                for x in 0..width {
                    let sx = width - 1 - x;
                    let px = [src_row[sx * 3], src_row[sx * 3 + 1], src_row[sx * 3 + 2]];
                    let out_px = apply_isp_pixel(px, &m, wb, tone);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&out_px);
                }
            } else {
                for x in 0..width {
                    let px = [src_row[x * 3], src_row[x * 3 + 1], src_row[x * 3 + 2]];
                    let out_px = apply_isp_pixel(px, &m, wb, tone);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&out_px);
                }
            }
        }
    };

    parallel_rows_mut(dst_slice, row_bytes, height, pixels, 262_144, |y0, chunk| {
        process_rows(chunk, y0);
    });
    0
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn still_finish_pixel(
    r_in: f32,
    g_in: f32,
    b_in: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    use_ccm: bool,
    lift: f32,
    white: f32,
    highlight_threshold: f32,
    max_idx: f32,
) -> [usize; 3] {
    let r = (r_in * gains[0]).clamp(0.0, white);
    let g = (g_in * gains[1]).clamp(0.0, white);
    let b = (b_in * gains[2]).clamp(0.0, white);

    let (mut o0, mut o1, mut o2) = if use_ccm {
        let mut c0 = m[0] * r + m[1] * g + m[2] * b;
        let c1 = m[3] * r + m[4] * g + m[5] * b;
        let mut c2 = m[6] * r + m[7] * g + m[8] * b;
        if g > highlight_threshold * white {
            if c0 < r {
                c0 = r;
            }
            if c2 < b {
                c2 = b;
            }
        }
        (c0.clamp(0.0, white), c1.clamp(0.0, white), c2.clamp(0.0, white))
    } else {
        (r, g, b)
    };

    if (lift - 1.0).abs() > 1e-6 {
        o0 = (o0 * lift).clamp(0.0, white);
        o1 = (o1 * lift).clamp(0.0, white);
        o2 = (o2 * lift).clamp(0.0, white);
    }

    [
        (o0 + 0.5).clamp(0.0, max_idx) as usize,
        (o1 + 0.5).clamp(0.0, max_idx) as usize,
        (o2 + 0.5).clamp(0.0, max_idx) as usize,
    ]
}

/// Fused linear still ISP: linear WB -> CCM (with highlight protection) -> lift -> sRGB LUT.
///
/// # Safety
/// `src` must be valid for `pixels * 3` aligned `f32` values, `dst` for `pixels * 3 * out_bytes`
/// bytes (aligned for `u16` when `out_bytes == 2`), `lut` for `lut_len * out_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v1(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    unsafe {
        mars_isp_still_finish_v2(
            src, dst, pixels, gains, matrix, use_ccm, lift, white_level, 0.70, lut, lut_len, out_bytes,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_still_v2_typed<L: Copy + Send + Sync>(
    src_slice: &[f32],
    dst_slice: &mut [L],
    lut_slice: &[L],
    pixels: usize,
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let run_chunk = |_: usize, s_chunk: &[f32], d_chunk: &mut [L]| {
        for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.chunks_exact_mut(3)) {
            let [i0, i1, i2] = still_finish_pixel(
                sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
            );
            dp[0] = lut_slice[i0];
            dp[1] = lut_slice[i1];
            dp[2] = lut_slice[i2];
        }
    };
    let threads = parallel_threads(pixels, pixels, 262_144);
    if threads > 1 {
        let px_per = pixels.div_ceil(threads) * 3;
        std::thread::scope(|scope| {
            for (sc, dc) in src_slice.chunks(px_per).zip(dst_slice.chunks_mut(px_per)) {
                scope.spawn(move || run_chunk(0, sc, dc));
            }
        });
    } else {
        run_chunk(0, src_slice, dst_slice);
    }
}

/// Fused linear still ISP with configurable highlight protection threshold.
///
/// # Safety
/// Same requirements as `mars_isp_still_finish_v1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v2(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    if src.is_null()
        || dst.is_null()
        || gains.is_null()
        || matrix.is_null()
        || lut.is_null()
        || !src.is_aligned()
        || lut_len == 0
        || !white_level.is_finite()
        || white_level <= 0.0
        || !lift.is_finite()
        || lift < 0.0
        || !highlight_threshold.is_finite()
    {
        return -1;
    }
    if pixels == 0 {
        return 0;
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };

    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            finish_still_v2_typed(src_slice, dst_slice, lut_slice, pixels, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_v2_typed(src_slice, dst_slice, lut_slice, pixels, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_avx2<L: Copy>(
    sr: &[f32],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    cx: f32,
    dy2: f32,
    edge: f32,
    start: f32,
    inv_slope: f32,
    ref_scale: f32,
    max_gain: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let dy2_v = _mm256_set1_ps(dy2);
    let start_v = _mm256_set1_ps(start);
    let inv_slope_v = _mm256_set1_ps(inv_slope);
    let edge_v = _mm256_set1_ps(edge);
    let ref_on = ref_scale > 1.0;
    let ref_scale_v = _mm256_set1_ps(ref_scale);
    let max_gain_v = _mm256_set1_ps(max_gain);
    let g0_v = _mm256_set1_ps(gains[0]);
    let g1_v = _mm256_set1_ps(gains[1]);
    let g2_v = _mm256_set1_ps(gains[2]);
    let white_v = _mm256_set1_ps(white);
    let hi_w_v = _mm256_set1_ps(hi_thr * white);
    let max_idx_v = _mm256_set1_ps(max_idx);
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = _mm256_set1_ps(lift);
    let dx_step = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

    let m00 = _mm256_set1_ps(m[0]); let m01 = _mm256_set1_ps(m[1]); let m02 = _mm256_set1_ps(m[2]);
    let m10 = _mm256_set1_ps(m[3]); let m11 = _mm256_set1_ps(m[4]); let m12 = _mm256_set1_ps(m[5]);
    let m20 = _mm256_set1_ps(m[6]); let m21 = _mm256_set1_ps(m[7]); let m22 = _mm256_set1_ps(m[8]);

    let mut x = 0usize;
    while x + 8 <= width {
        unsafe {
            let mut r_in_a = [0.0f32; 8];
            let mut g_in_a = [0.0f32; 8];
            let mut b_in_a = [0.0f32; 8];
            let sp = sr.as_ptr().add(x * 3);
            for i in 0..8 {
                r_in_a[i] = *sp.add(i * 3);
                g_in_a[i] = *sp.add(i * 3 + 1);
                b_in_a[i] = *sp.add(i * 3 + 2);
            }
            let r_in = _mm256_loadu_ps(r_in_a.as_ptr());
            let g_in = _mm256_loadu_ps(g_in_a.as_ptr());
            let b_in = _mm256_loadu_ps(b_in_a.as_ptr());

            let dx = _mm256_add_ps(_mm256_set1_ps(x as f32 - cx), dx_step);
            let d = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), dy2_v));
            let over = _mm256_max_ps(_mm256_sub_ps(d, start_v), zero);
            let mut sg = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(over, inv_slope_v)));
            if ref_on {
                sg = _mm256_min_ps(_mm256_mul_ps(sg, ref_scale_v), max_gain_v);
            }
            sg = _mm256_max_ps(sg, edge_v);

            let r = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(r_in, sg), g0_v), zero), white_v);
            let g = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(g_in, sg), g1_v), zero), white_v);
            let b = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(b_in, sg), g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
                let c1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
                let mut c2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
                let hi = _mm256_cmp_ps::<_CMP_GT_OQ>(g, hi_w_v);
                c0 = _mm256_blendv_ps(c0, _mm256_max_ps(c0, r), hi);
                c2 = _mm256_blendv_ps(c2, _mm256_max_ps(c2, b), hi);
                (
                    _mm256_min_ps(_mm256_max_ps(c0, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c1, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o0, lift_v), zero), white_v);
                o1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o1, lift_v), zero), white_v);
                o2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o2, lift_v), zero), white_v);
            }

            let i0_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o0, half), zero), max_idx_v));
            let i1_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o1, half), zero), max_idx_v));
            let i2_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o2, half), zero), max_idx_v));

            let mut i0_a = [0i32; 8];
            let mut i1_a = [0i32; 8];
            let mut i2_a = [0i32; 8];
            _mm256_storeu_si256(i0_a.as_mut_ptr().cast::<__m256i>(), i0_v);
            _mm256_storeu_si256(i1_a.as_mut_ptr().cast::<__m256i>(), i1_v);
            _mm256_storeu_si256(i2_a.as_mut_ptr().cast::<__m256i>(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_neon<L: Copy>(
    sr: &[f32],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    cx: f32,
    dy2: f32,
    edge: f32,
    start: f32,
    inv_slope: f32,
    ref_scale: f32,
    max_gain: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let dy2_v = unsafe { vdupq_n_f32(dy2) };
    let start_v = unsafe { vdupq_n_f32(start) };
    let inv_slope_v = unsafe { vdupq_n_f32(inv_slope) };
    let edge_v = unsafe { vdupq_n_f32(edge) };
    let ref_on = ref_scale > 1.0;
    let ref_scale_v = unsafe { vdupq_n_f32(ref_scale) };
    let max_gain_v = unsafe { vdupq_n_f32(max_gain) };
    let g0_v = unsafe { vdupq_n_f32(gains[0]) };
    let g1_v = unsafe { vdupq_n_f32(gains[1]) };
    let g2_v = unsafe { vdupq_n_f32(gains[2]) };
    let white_v = unsafe { vdupq_n_f32(white) };
    let hi_w_v = unsafe { vdupq_n_f32(hi_thr * white) };
    let max_idx_v = unsafe { vdupq_n_f32(max_idx) };
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = unsafe { vdupq_n_f32(lift) };
    let step_arr = [0.0f32, 1.0, 2.0, 3.0];
    let dx_step = unsafe { vld1q_f32(step_arr.as_ptr()) };

    let m00 = unsafe { vdupq_n_f32(m[0]) }; let m01 = unsafe { vdupq_n_f32(m[1]) }; let m02 = unsafe { vdupq_n_f32(m[2]) };
    let m10 = unsafe { vdupq_n_f32(m[3]) }; let m11 = unsafe { vdupq_n_f32(m[4]) }; let m12 = unsafe { vdupq_n_f32(m[5]) };
    let m20 = unsafe { vdupq_n_f32(m[6]) }; let m21 = unsafe { vdupq_n_f32(m[7]) }; let m22 = unsafe { vdupq_n_f32(m[8]) };

    let mut x = 0usize;
    while x + 4 <= width {
        unsafe {
            let px = vld3q_f32(sr.as_ptr().add(x * 3));
            let dx = vaddq_f32(vdupq_n_f32(x as f32 - cx), dx_step);
            let d = vsqrtq_f32(vaddq_f32(vmulq_f32(dx, dx), dy2_v));
            let over = vmaxq_f32(vsubq_f32(d, start_v), zero);
            let mut sg = vdivq_f32(one, vaddq_f32(one, vmulq_f32(over, inv_slope_v)));
            if ref_on {
                sg = vminq_f32(vmulq_f32(sg, ref_scale_v), max_gain_v);
            }
            sg = vmaxq_f32(sg, edge_v);

            let r = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.0, sg), g0_v), zero), white_v);
            let g = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.1, sg), g1_v), zero), white_v);
            let b = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.2, sg), g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = vaddq_f32(vaddq_f32(vmulq_f32(m00, r), vmulq_f32(m01, g)), vmulq_f32(m02, b));
                let c1 = vaddq_f32(vaddq_f32(vmulq_f32(m10, r), vmulq_f32(m11, g)), vmulq_f32(m12, b));
                let mut c2 = vaddq_f32(vaddq_f32(vmulq_f32(m20, r), vmulq_f32(m21, g)), vmulq_f32(m22, b));
                let hi = vcgtq_f32(g, hi_w_v);
                c0 = vbslq_f32(hi, vmaxq_f32(c0, r), c0);
                c2 = vbslq_f32(hi, vmaxq_f32(c2, b), c2);
                (
                    vminq_f32(vmaxq_f32(c0, zero), white_v),
                    vminq_f32(vmaxq_f32(c1, zero), white_v),
                    vminq_f32(vmaxq_f32(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = vminq_f32(vmaxq_f32(vmulq_f32(o0, lift_v), zero), white_v);
                o1 = vminq_f32(vmaxq_f32(vmulq_f32(o1, lift_v), zero), white_v);
                o2 = vminq_f32(vmaxq_f32(vmulq_f32(o2, lift_v), zero), white_v);
            }

            let i0_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o0, half), zero), max_idx_v));
            let i1_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o1, half), zero), max_idx_v));
            let i2_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o2, half), zero), max_idx_v));

            let mut i0_a = [0u32; 4];
            let mut i1_a = [0u32; 4];
            let mut i2_a = [0u32; 4];
            vst1q_u32(i0_a.as_mut_ptr(), i0_v);
            vst1q_u32(i1_a.as_mut_ptr(), i1_v);
            vst1q_u32(i2_a.as_mut_ptr(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 4;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn finish_still_v3_typed<L: Copy + Send + Sync>(
    src_slice: &[f32],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
    sh: [f32; 7],
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let [cx, cy, edge, start, slope, ref_r, boost] = sh;
    let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let row_samples = width * 3;
    let pixels = width * height;

    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let _use_avx2 = false;

    let run_rows = |y0: usize, s_chunk: &[f32], d_chunk: &mut [L]| {
        for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            let dy2 = dy * dy;
            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if use_avx2 && width >= 8 {
                x_tail = unsafe {
                    finish_still_v3_row_avx2(
                        sr, dr, lut_slice, width, cx, dy2, edge, start, inv_slope,
                        ref_scale, max_gain, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 4 {
                x_tail = unsafe {
                    finish_still_v3_row_neon(
                        sr, dr, lut_slice, width, cx, dy2, edge, start, inv_slope,
                        ref_scale, max_gain, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            for x in x_tail..width {
                let dx = x as f32 - cx;
                let d = (dx * dx + dy2).sqrt();
                let over = (d - start).max(0.0);
                let mut sg = 1.0 / (1.0 + over * inv_slope);
                if ref_scale > 1.0 {
                    sg = (sg * ref_scale).min(max_gain);
                }
                sg = sg.max(edge);
                let sp = &sr[x * 3..x * 3 + 3];
                let dp = &mut dr[x * 3..x * 3 + 3];
                let [i0, i1, i2] = still_finish_pixel(
                    sp[0] * sg, sp[1] * sg, sp[2] * sg,
                    gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                );
                dp[0] = lut_slice[i0];
                dp[1] = lut_slice[i1];
                dp[2] = lut_slice[i2];
            }
        }
    };

    parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144, run_rows);
}

/// Fused linear WB -> optional radial shading -> CCM (highlight protection) -> lift -> sRGB LUT.
/// `shade_params`: optional pointer to 7 f32 `[cx, cy, edge, start, slope, ref_r, boost]` (or null).
///
/// # Safety
/// Same requirements as `mars_isp_still_finish_v2`, plus `src` must have `width * height * 3` f32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v3(
    src: *const f32,
    dst: *mut u8,
    width: usize,
    height: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    shade_params: *const [f32; 7],
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if shade_params.is_null() {
        return unsafe {
            mars_isp_still_finish_v2(
                src, dst, pixels, gains, matrix, use_ccm, lift, white_level,
                highlight_threshold, lut, lut_len, out_bytes,
            )
        };
    }
    if src.is_null()
        || dst.is_null()
        || gains.is_null()
        || matrix.is_null()
        || lut.is_null()
        || !src.is_aligned()
        || lut_len == 0
        || !white_level.is_finite()
        || white_level <= 0.0
        || !lift.is_finite()
        || lift < 0.0
        || !highlight_threshold.is_finite()
    {
        return -1;
    }
    if pixels == 0 {
        return 0;
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }
    let sh = unsafe { *shade_params };
    if !sh[4].is_finite() || sh[4] <= 0.0 {
        return -1;
    }
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };

    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            finish_still_v3_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_v3_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_still_u16_typed<L: Copy + Send + Sync>(
    src_slice: &[u16],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
    sh: Option<[f32; 7]>,
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let row_samples = width * 3;
    let pixels = width * height;
    let run_rows = |y0: usize, s_chunk: &[u16], d_chunk: &mut [L]| {
        if let Some([cx, cy, edge, start, slope, ref_r, boost]) = sh {
            let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
            let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
            let inv_slope = 1.0 / slope;
            for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
                let dy = (y0 + dy_i) as f32 - cy;
                let dy2 = dy * dy;
                for x in 0..width {
                    let dx = x as f32 - cx;
                    let d = (dx * dx + dy2).sqrt();
                    let over = (d - start).max(0.0);
                    let mut sg = 1.0 / (1.0 + over * inv_slope);
                    if ref_scale > 1.0 {
                        sg = (sg * ref_scale).min(max_gain);
                    }
                    sg = sg.max(edge);
                    let o = x * 3;
                    let [i0, i1, i2] = still_finish_pixel(
                        f32::from(sr[o]) * sg, f32::from(sr[o + 1]) * sg, f32::from(sr[o + 2]) * sg,
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dr[o] = lut_slice[i0];
                    dr[o + 1] = lut_slice[i1];
                    dr[o + 2] = lut_slice[i2];
                }
            }
        } else {
            for (sr, dr) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)) {
                for (sp, dp) in sr.chunks_exact(3).zip(dr.chunks_exact_mut(3)) {
                    let [i0, i1, i2] = still_finish_pixel(
                        f32::from(sp[0]), f32::from(sp[1]), f32::from(sp[2]),
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dp[0] = lut_slice[i0];
                    dp[1] = lut_slice[i1];
                    dp[2] = lut_slice[i2];
                }
            }
        }
    };
    parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144, run_rows);
}

/// Zero-alloc `uint16` version of `mars_isp_still_finish_v3` (skips 240 MB float32 conversion).
///
/// # Safety
/// `src` must have `width * height * 3` `u16` elements; `dst` and `lut` must be valid for `out_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_u16_v1(
    src: *const u16,
    dst: *mut u8,
    width: usize,
    height: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    shade_params: *const [f32; 7],
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    if src.is_null()
        || dst.is_null()
        || gains.is_null()
        || matrix.is_null()
        || lut.is_null()
        || !src.is_aligned()
        || lut_len == 0
        || !white_level.is_finite()
        || white_level <= 0.0
        || !lift.is_finite()
        || lift < 0.0
        || !highlight_threshold.is_finite()
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return 0;
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<u16>() {
        return -1;
    }
    let sh = if shade_params.is_null() {
        None
    } else {
        let s = unsafe { *shade_params };
        if !s[4].is_finite() || s[4] <= 0.0 {
            return -1;
        }
        Some(s)
    };
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };
    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            finish_still_u16_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_u16_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

/// Build an sRGB tone LUT (uint8 or uint16) with optional extra shadow gamma and Reinhard shoulder.
///
/// # Safety
/// `lut` must be valid, writable and aligned for `len` elements of `sample_bytes` bytes.
#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_srgb_lut_v1(
    lut: *mut u8,
    len: usize,
    gamma: f32,
    shoulder: f32,
    sample_bytes: usize,
) -> i32 {
    if lut.is_null() || len < 2 || !gamma.is_finite() || gamma <= 0.0 || !shoulder.is_finite() || shoulder < 0.0 {
        return -1;
    }
    let denom = (len - 1) as f32;
    let eval = |i: usize| -> f32 {
        let mut x = (i as f32) / denom;
        if shoulder > 0.0 {
            x = ((1.0 + shoulder) * x) / (1.0 + shoulder * x);
        }
        let mut y = if x <= 0.003_130_8 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        if (gamma - 1.0).abs() > 1e-4 {
            y = y.clamp(0.0, 1.0).powf(gamma);
        }
        y.clamp(0.0, 1.0)
    };
    match sample_bytes {
        1 if len <= isize::MAX as usize => {
            let out = unsafe { core::slice::from_raw_parts_mut(lut, len) };
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = (eval(i) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
            0
        }
        2 if len <= isize::MAX as usize / core::mem::size_of::<u16>() && lut.cast::<u16>().is_aligned() => {
            let out = unsafe { core::slice::from_raw_parts_mut(lut.cast::<u16>(), len) };
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = (eval(i) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            }
            0
        }
        _ => -1,
    }
}

fn flip_rgb_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    hflip: bool,
    vflip: bool,
) {
    let row_elems = width * 3;
    let pixels = width * height;
    parallel_rows_mut(dst, row_elems, height, pixels, 131_072, |y0, chunk| {
        for (dy, dst_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let sy = if vflip { height - 1 - y } else { y };
            let src_row = &src[sy * row_elems..(sy + 1) * row_elems];
            if hflip {
                for x in 0..width {
                    let sx = (width - 1 - x) * 3;
                    let dx = x * 3;
                    dst_row[dx] = src_row[sx];
                    dst_row[dx + 1] = src_row[sx + 1];
                    dst_row[dx + 2] = src_row[sx + 2];
                }
            } else {
                dst_row.copy_from_slice(src_row);
            }
        }
    });
}

/// Flip contiguous RGB8 or RGB16 buffer horizontally and/or vertically.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_flip_rgb_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    hflip: i32,
    vflip: i32,
    sample_bytes: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let hf = hflip != 0;
    let vf = vflip != 0;
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            flip_rgb_typed(s, d, width, height, hf, vf);
            0
        }
        2 if samples <= isize::MAX as usize / core::mem::size_of::<u16>()
            && src.cast::<u16>().is_aligned()
            && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            flip_rgb_typed(s, d, width, height, hf, vf);
            0
        }
        _ => -1,
    }
}

#[allow(clippy::too_many_arguments)]
fn auto_wb_lift_impl<S: Copy>(
    src: &[S],
    to_f32: impl Fn(S) -> f32,
    width: usize,
    height: usize,
    m: [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    ring_lo: f32,
    ring_hi: f32,
    chroma_max: f32,
    target_med: f32,
    gains: &mut [f32; 3],
) -> f32 {
    let pixels = width * height;
    let step = if pixels > 80_000 {
        ((pixels as f32 / 80_000.0).sqrt() as usize).max(1)
    } else {
        1
    };
    let sh = height.div_ceil(step);
    let sw = width.div_ceil(step);
    let cy = (sh.saturating_sub(1)) as f32 * 0.5;
    let cx = (sw.saturating_sub(1)) as f32 * 0.5;
    let rmax = cy.min(cx).max(1.0);
    let full_frame = ring_lo <= 0.0 && ring_hi >= 1.0;
    let r2_lo = (ring_lo.max(0.0) * rmax) * (ring_lo.max(0.0) * rmax);
    let r2_hi = (ring_hi.max(ring_lo) * rmax) * (ring_hi.max(ring_lo) * rmax);
    let chroma_thr = f64::from(if chroma_max.is_finite() && chroma_max > 0.0 { chroma_max } else { 0.22 });
    let tgt_frac = if target_med.is_finite() && target_med > 0.0 { target_med } else { 0.16 };
    let floor = (white_level * 0.004).max(2.0);

    if compute_wb != 0 {
        let mut sum_r = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut cnt = 0usize;
        let mut neu_r = 0.0f64;
        let mut neu_g = 0.0f64;
        let mut neu_b = 0.0f64;
        let mut neu_cnt = 0usize;
        let wb_floor = (white_level * 0.02).max(2.0);
        let wb_ceil = white_level * 0.90;
        for sy in 0..sh {
            let dy = sy as f32 - cy;
            let dy2 = dy * dy;
            let y = sy * step;
            let row = &src[y * width * 3..(y + 1) * width * 3];
            for sx in 0..sw {
                if !full_frame {
                    let dx = sx as f32 - cx;
                    let r2 = dx * dx + dy2;
                    if r2 < r2_lo || r2 > r2_hi {
                        continue;
                    }
                }
                let o = (sx * step) * 3;
                let r = to_f32(row[o]);
                let g = to_f32(row[o + 1]);
                let b = to_f32(row[o + 2]);
                let mx = r.max(g).max(b);
                if mx > wb_floor && mx <= wb_ceil {
                    let rf = f64::from(r.max(0.0));
                    let gf = f64::from(g.max(0.0));
                    let bf = f64::from(b.max(0.0));
                    sum_r += rf;
                    sum_g += gf;
                    sum_b += bf;
                    cnt += 1;
                    let g_den = gf.max(1.0);
                    let chroma = (rf - gf).abs().max((bf - gf).abs()) / g_den;
                    if chroma < chroma_thr {
                        neu_r += rf;
                        neu_g += gf;
                        neu_b += bf;
                        neu_cnt += 1;
                    }
                }
            }
        }
        let (sr, sg, sb, use_cnt) = if neu_cnt >= 128 {
            (neu_r, neu_g, neu_b, neu_cnt)
        } else {
            (sum_r, sum_g, sum_b, cnt)
        };
        if use_cnt >= 64 && sr > 1.0 && sg > 1.0 && sb > 1.0 {
            gains[0] = ((sg / sr) as f32).clamp(0.01, 4.0);
            gains[1] = 1.0;
            gains[2] = ((sg / sb) as f32).clamp(0.01, 4.0);
        }
    }

    let ccm_on = use_ccm != 0;
    let mut ring_vals = Vec::with_capacity(sh * sw / 2 + 16);
    let mut all_vals = Vec::with_capacity(sh * sw / 4 + 16);
    for sy in 0..sh {
        let dy = sy as f32 - cy;
        let dy2 = dy * dy;
        let y = sy * step;
        let row = &src[y * width * 3..(y + 1) * width * 3];
        for sx in 0..sw {
            let in_ring = if full_frame {
                true
            } else {
                let dx = sx as f32 - cx;
                let r2 = dx * dx + dy2;
                r2 >= r2_lo && r2 <= r2_hi
            };
            let o = (sx * step) * 3;
            let mut r = (to_f32(row[o]) * gains[0]).clamp(0.0, white_level);
            let mut g = (to_f32(row[o + 1]) * gains[1]).clamp(0.0, white_level);
            let mut b = (to_f32(row[o + 2]) * gains[2]).clamp(0.0, white_level);
            if ccm_on {
                let nr = (m[0] * r + m[1] * g + m[2] * b).clamp(0.0, white_level);
                let ng = (m[3] * r + m[4] * g + m[5] * b).clamp(0.0, white_level);
                let nb = (m[6] * r + m[7] * g + m[8] * b).clamp(0.0, white_level);
                r = nr;
                g = ng;
                b = nb;
            }
            let luma = r.max(g).max(b);
            if luma > floor {
                if in_ring {
                    ring_vals.push(luma);
                } else if ring_vals.len() < 256 {
                    all_vals.push(luma);
                }
            }
        }
    }

    let vals = if ring_vals.len() >= 256 {
        &mut ring_vals
    } else {
        ring_vals.extend_from_slice(&all_vals);
        &mut ring_vals
    };
    if vals.len() < 256 {
        1.0
    } else {
        let mid = vals.len() / 2;
        let (_, nth, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let med = *nth;
        let target = tgt_frac * white_level;
        if med >= target {
            1.0
        } else {
            let g = (target / med.max(1.0)).min(3.5);
            if g >= 1.05 { g } else { 1.0 }
        }
    }
}

/// Compute gray-world WB gains (when `compute_wb != 0`) and dim-lift gain over a configurable ring/region.
/// Set `ring_lo <= 0.0` and `ring_hi >= 1.0` to sample the entire frame (non-fisheye).
///
/// # Safety
/// `rgb` must be valid and aligned for `width * height * 3` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_v2(
    rgb: *const f32,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    ring_lo: f32,
    ring_hi: f32,
    chroma_max: f32,
    target_med: f32,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    if rgb.is_null()
        || matrix.is_null()
        || in_out_gains.is_null()
        || out_lift.is_null()
        || !rgb.is_aligned()
        || width == 0
        || height == 0
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }
    let src = unsafe { core::slice::from_raw_parts(rgb, samples) };
    let m = unsafe { *matrix };
    let mut gains = unsafe { *in_out_gains };
    let lift = auto_wb_lift_impl(
        src, |v| v, width, height, m, use_ccm, white_level, compute_wb,
        ring_lo, ring_hi, chroma_max, target_med, &mut gains,
    );
    unsafe {
        *in_out_gains = gains;
        *out_lift = lift;
    }
    0
}

/// Zero-alloc `uint16` version of `mars_isp_auto_wb_lift_v2`.
///
/// # Safety
/// `rgb` must be valid and aligned for `width * height * 3` `u16` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_u16_v1(
    rgb: *const u16,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    ring_lo: f32,
    ring_hi: f32,
    chroma_max: f32,
    target_med: f32,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    if rgb.is_null()
        || matrix.is_null()
        || in_out_gains.is_null()
        || out_lift.is_null()
        || !rgb.is_aligned()
        || width == 0
        || height == 0
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<u16>() {
        return -1;
    }
    let src = unsafe { core::slice::from_raw_parts(rgb, samples) };
    let m = unsafe { *matrix };
    let mut gains = unsafe { *in_out_gains };
    let lift = auto_wb_lift_impl(
        src, f32::from, width, height, m, use_ccm, white_level, compute_wb,
        ring_lo, ring_hi, chroma_max, target_med, &mut gains,
    );
    unsafe {
        *in_out_gains = gains;
        *out_lift = lift;
    }
    0
}

/// Compute single-pass frame statistics `[min, max, mean, clipped_pct, focus_tenengrad]`.
///
/// # Safety
/// `buf` must be valid for `width * height * channels * sample_bytes`; `out_stats` for 5 `f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_frame_stats_v1(
    buf: *const u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    white_level: f32,
    out_stats: *mut [f32; 5],
) -> i32 {
    if buf.is_null() || out_stats.is_null() || width < 3 || height < 3 || (channels != 1 && channels != 3) {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(channels) else {
        return -1;
    };
    let wl = if white_level.is_finite() && white_level > 0.0 { white_level } else { 255.0 };
    let clip_thr = wl * 0.98;

    fn stats_typed<T: Copy>(
        s: &[T],
        to_f32: impl Fn(T) -> f32,
        w: usize,
        h: usize,
        ch: usize,
        clip_thr: f32,
    ) -> [f32; 5] {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut clipped = 0usize;
        let mut grad_sum = 0.0f64;
        let mut grad_cnt = 0usize;
        let step = if w * h > 250_000 { 2 } else { 1 };
        let stride = w * ch;
        for y in (1..h - 1).step_by(step) {
            let row = &s[y * stride..(y + 1) * stride];
            let prev = &s[(y - 1) * stride..y * stride];
            let next = &s[(y + 1) * stride..(y + 2) * stride];
            for x in (1..w - 1).step_by(step) {
                let o = x * ch;
                let v = if ch == 1 {
                    to_f32(row[o])
                } else {
                    (to_f32(row[o]) + to_f32(row[o + 1]) + to_f32(row[o + 2])) * (1.0 / 3.0)
                };
                if v < mn { mn = v; }
                if v > mx { mx = v; }
                sum += f64::from(v);
                let is_clip = if ch == 1 {
                    v >= clip_thr
                } else {
                    to_f32(row[o]).max(to_f32(row[o + 1])).max(to_f32(row[o + 2])) >= clip_thr
                };
                if is_clip { clipped += 1; }
                let (l, r, u, d) = if ch == 1 {
                    (to_f32(row[o - 1]), to_f32(row[o + 1]), to_f32(prev[o]), to_f32(next[o]))
                } else {
                    (to_f32(row[o - 2]), to_f32(row[o + 4]), to_f32(prev[o + 1]), to_f32(next[o + 1]))
                };
                let gx = r - l;
                let gy = d - u;
                grad_sum += f64::from(gx * gx + gy * gy);
                grad_cnt += 1;
            }
        }
        let cnt = grad_cnt.max(1) as f64;
        [
            if mn.is_finite() { mn } else { 0.0 },
            if mx.is_finite() { mx } else { 0.0 },
            (sum / cnt) as f32,
            (clipped as f64 / cnt * 100.0) as f32,
            (grad_sum / cnt).sqrt() as f32,
        ]
    }

    let res = match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(buf, samples) };
            stats_typed(s, f32::from, width, height, channels, clip_thr)
        }
        2 if samples <= isize::MAX as usize / core::mem::size_of::<u16>() && buf.cast::<u16>().is_aligned() => {
            let s = unsafe { core::slice::from_raw_parts(buf.cast::<u16>(), samples) };
            stats_typed(s, f32::from, width, height, channels, clip_thr)
        }
        _ => return -1,
    };
    unsafe { *out_stats = res };
    0
}

/// Compute gray-world WB gains and dim-lift gain using default fisheye ring parameters.
///
/// # Safety
/// Same requirements as `mars_isp_auto_wb_lift_v2`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_v1(
    rgb: *const f32,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    unsafe {
        mars_isp_auto_wb_lift_v2(
            rgb, width, height, matrix, use_ccm, white_level, compute_wb,
            0.32, 0.78, 0.22, 0.16, in_out_gains, out_lift,
        )
    }
}

/// Neutralize sensor-clipped pixels (where green >= 0.98 * white_level or WB-scaled channel >= white_level) in-place.
/// Supports `sample_bytes` = 2 (`u16`) or 4 (`f32`).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_neutralize_clipped_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    white_level: f32,
    gains: *const [f32; 3],
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || gains.is_null() || width == 0 || height == 0 || !white_level.is_finite() || white_level <= 0.0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let g = unsafe { *gains };
    let g0 = g[0].max(1e-3);
    let g1 = g[1].max(1e-3);
    let g2 = g[2].max(1e-3);
    let inv0 = 1.0 / g0;
    let inv1 = 1.0 / g1;
    let inv2 = 1.0 / g2;
    let green_thr = 0.98 * white_level;
    let row_elems = width * 3;

    fn run_typed<T: Copy + Send + Sync>(
        buf: &mut [T],
        height: usize,
        pixels: usize,
        row_elems: usize,
        white_level: f32,
        green_thr: f32,
        g: [f32; 3],
        inv: [f32; 3],
        to_f32: impl Fn(T) -> f32 + Sync,
        from_f32: impl Fn(f32) -> T + Sync,
    ) {
        parallel_rows_mut(buf, row_elems, height, pixels, 131_072, |_, chunk| {
            for px in chunk.chunks_exact_mut(3) {
                let r = to_f32(px[0]);
                let gr = to_f32(px[1]);
                let b = to_f32(px[2]);
                if gr < green_thr {
                    continue;
                }
                let wr = r * g[0];
                let wg = gr * g[1];
                let wb = b * g[2];
                let top = wr.max(wg).max(wb);
                if top >= white_level {
                    px[0] = from_f32(top * inv[0]);
                    px[1] = from_f32(top * inv[1]);
                    px[2] = from_f32(top * inv[2]);
                }
            }
        });
    }

    match sample_bytes {
        2 if samples <= isize::MAX as usize / core::mem::size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { core::slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            run_typed(
                buf, height, pixels, row_elems, white_level, green_thr,
                [g0, g1, g2], [inv0, inv1, inv2],
                |v| f32::from(v),
                |v| (v + 0.5).clamp(0.0, 65535.0) as u16,
            );
            0
        }
        4 if samples <= isize::MAX as usize / core::mem::size_of::<f32>() && rgb.cast::<f32>().is_aligned() => {
            let buf = unsafe { core::slice::from_raw_parts_mut(rgb.cast::<f32>(), samples) };
            run_typed(
                buf, height, pixels, row_elems, white_level, green_thr,
                [g0, g1, g2], [inv0, inv1, inv2],
                |v| v,
                |v| v,
            );
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_wb() -> [[u8; 256]; 3] {
        let mut table = [0u8; 256];
        for (i, v) in table.iter_mut().enumerate() {
            *v = i as u8;
        }
        [table, table, table]
    }

    #[test]
    fn isp_apply_handles_null_and_zero_pixels() {
        let m = [1024, 0, 0, 0, 1024, 0, 0, 0, 1024];
        let wb = identity_wb();
        let tone = wb[0];
        let mut buf = [10u8, 20, 30];
        unsafe {
            call_camera_isp_apply_v1(core::ptr::null(), buf.as_mut_ptr(), 1, &m, &wb, &tone);
            call_camera_isp_apply_v1(buf.as_ptr(), core::ptr::null_mut(), 1, &m, &wb, &tone);
            call_camera_isp_apply_v1(buf.as_ptr(), buf.as_mut_ptr(), 0, &m, &wb, &tone);
            call_camera_isp_apply_v1(buf.as_ptr(), buf.as_mut_ptr(), 1, core::ptr::null(), &wb, &tone);
        }
        assert_eq!(buf, [10, 20, 30]);
    }

    #[test]
    fn isp_apply_q10_rounding_clamping_and_inplace() {
        let matrix = [1536, -256, 0, 0, 1024, 512, -512, 0, 2048];
        let wb = identity_wb();
        let tone: [u8; 256] = core::array::from_fn(|i| (255 - i) as u8);
        let src = [100u8, 120, 140, 250, 200, 10];
        let mut dst = [0u8; 6];
        unsafe {
            call_camera_isp_apply_v1(src.as_ptr(), dst.as_mut_ptr(), 2, &matrix, &wb, &tone);
        }
        // Pixel 0:
        // c0 = (100*1536 - 120*256 + 512) >> 10 = (153600 - 30720 + 512) >> 10 = 123392 >> 10 = 120
        // c1 = (120*1024 + 140*512 + 512) >> 10 = (122880 + 71680 + 512) >> 10 = 195072 >> 10 = 190
        // c2 = (-100*512 + 140*2048 + 512) >> 10 = (-51200 + 286720 + 512) >> 10 = 236032 >> 10 = 230
        assert_eq!(&dst[..3], &[255 - 120, 255 - 190, 255 - 230]);
        // Pixel 1 clamps c0 to 255, c2 to 0
        assert_eq!(&dst[3..6], &[0, 255 - 205, 255]);

        let mut inplace = src;
        unsafe {
            call_camera_isp_apply_v1(
                inplace.as_ptr(),
                inplace.as_mut_ptr(),
                2,
                &matrix,
                &wb,
                &tone,
            );
        }
        assert_eq!(inplace, dst);
    }

    #[test]
    fn isp_apply_flipped_matches_manual_for_all_modes() {
        let matrix = [1024, 0, 0, 0, 1024, 0, 0, 0, 1024];
        let wb = identity_wb();
        let tone: [u8; 256] = core::array::from_fn(|i| i as u8);
        let (w, h) = (3, 3);
        let src: [u8; 27] = core::array::from_fn(|i| i as u8);

        for (hf, vf) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let mut dst = [0u8; 27];
            unsafe {
                assert_eq!(
                    mars_isp_apply_flipped_v1(
                        src.as_ptr(),
                        dst.as_mut_ptr(),
                        w,
                        h,
                        hf,
                        vf,
                        &matrix,
                        &wb,
                        &tone,
                    ),
                    0
                );
            }
            let mut inplace = src;
            unsafe {
                assert_eq!(
                    mars_isp_apply_flipped_v1(
                        inplace.as_ptr(),
                        inplace.as_mut_ptr(),
                        w,
                        h,
                        hf,
                        vf,
                        &matrix,
                        &wb,
                        &tone,
                    ),
                    0
                );
            }
            assert_eq!(inplace, dst);
            for y in 0..h {
                for x in 0..w {
                    let sy = if vf != 0 { h - 1 - y } else { y };
                    let sx = if hf != 0 { w - 1 - x } else { x };
                    assert_eq!(
                        &dst[(y * w + x) * 3..(y * w + x) * 3 + 3],
                        &src[(sy * w + sx) * 3..(sy * w + sx) * 3 + 3]
                    );
                }
            }
        }
    }

    #[test]
    fn still_finish_u8_u16_and_highlight_protection() {
        let gains = [1.5f32, 1.0, 1.0];
        let matrix = [1.0f32, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 1.0];
        let lut8: [u8; 1024] = core::array::from_fn(|i| (i / 4) as u8);
        let lut16: [u16; 1024] = core::array::from_fn(|i| (i * 64) as u16);

        // Pixel 0: normal; Pixel 1: g > 0.70 * 1023 triggers highlight protection on R/B
        let src = [100.0f32, 100.0, 100.0, 200.0, 800.0, 200.0];
        let mut dst8 = [0u8; 6];
        unsafe {
            assert_eq!(
                mars_isp_still_finish_v1(
                    src.as_ptr(),
                    dst8.as_mut_ptr(),
                    2,
                    &gains,
                    &matrix,
                    1,
                    1.0,
                    1023.0,
                    lut8.as_ptr(),
                    lut8.len(),
                    1,
                ),
                0
            );
        }
        // Pixel 0: r=150 -> o0=100, g=100, b=100 -> o2=50
        assert_eq!(&dst8[..3], &[100 / 4, 100 / 4, 50 / 4]);
        // Pixel 1: r=300, g=800 (>716.1), highlight clamps o0 >= 300, o2 >= 200
        assert_eq!(&dst8[3..6], &[75, 200, 50]);

        let mut dst16 = [0u16; 6];
        unsafe {
            assert_eq!(
                mars_isp_still_finish_v1(
                    src.as_ptr(),
                    dst16.as_mut_ptr().cast::<u8>(),
                    2,
                    &gains,
                    &matrix,
                    1,
                    1.0,
                    1023.0,
                    lut16.as_ptr().cast::<u8>(),
                    lut16.len(),
                    2,
                ),
                0
            );
        }
        assert_eq!(&dst16[..3], &[100 * 64, 100 * 64, 50 * 64]);
    }

    #[test]
    fn srgb_lut_v1_gamma_and_shoulder() {
        let mut lut_base = [0u8; 256];
        let mut lut_dark = [0u8; 256];
        let mut lut_sh = [0u8; 256];
        unsafe {
            assert_eq!(mars_isp_srgb_lut_v1(lut_base.as_mut_ptr(), 256, 1.0, 0.0, 1), 0);
            assert_eq!(mars_isp_srgb_lut_v1(lut_dark.as_mut_ptr(), 256, 1.4, 0.0, 1), 0);
            assert_eq!(mars_isp_srgb_lut_v1(lut_sh.as_mut_ptr(), 256, 1.4, 2.0, 1), 0);
        }
        assert_eq!(lut_base[0], 0);
        assert_eq!(lut_base[255], 255);
        assert!(lut_dark[64] < lut_base[64]);
        assert!(lut_sh[64] > lut_dark[64]);
    }

    #[test]
    fn flip_rgb_and_auto_wb_lift_work() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut dst = [0u8; 12];
        unsafe {
            assert_eq!(mars_isp_flip_rgb_v1(src.as_ptr(), dst.as_mut_ptr(), 2, 2, 1, 1, 1), 0);
        }
        assert_eq!(dst, [10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3]);

        let img = vec![20.0f32; 64 * 64 * 3];
        let m = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut gains = [1.0f32; 3];
        let mut lift = 0.0f32;
        unsafe {
            assert_eq!(
                mars_isp_auto_wb_lift_v1(
                    img.as_ptr(), 64, 64, &m, 1, 1023.0, 1, &mut gains, &mut lift,
                ),
                0
            );
        }
        assert!((gains[0] - 1.0).abs() < 1e-4);
        assert!(lift > 3.0);
    }
}
