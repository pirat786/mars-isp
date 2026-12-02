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
mod demosaic_hq;
#[cfg(not(target_os = "android"))]
pub use demosaic_hq::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

#[cfg(not(target_os = "android"))]
mod post;

#[cfg(not(target_os = "android"))]
mod raw_extra;
#[cfg(not(target_os = "android"))]
pub use raw_extra::{
    mars_isp_denoise_bayer_v1, mars_isp_hotpix_cfa_v1, mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1,
};

/// Return the native library ABI version (currently 3).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_abi_version() -> u32 {
    3
}

#[cfg(target_arch = "aarch64")]
mod neon;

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

    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && pixels >= 262_144 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * row_bytes).enumerate() {
                        let y_start = t_idx * rows_per;
                        scope.spawn(move || process_rows(chunk, y_start));
                    }
                });
                return 0;
            }
        }
    }

    process_rows(dst_slice, 0);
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
            let run_chunk = |s_chunk: &[f32], d_chunk: &mut [u8]| {
                for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.chunks_exact_mut(3)) {
                    let [i0, i1, i2] = still_finish_pixel(
                        sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dp[0] = lut_slice[i0];
                    dp[1] = lut_slice[i1];
                    dp[2] = lut_slice[i2];
                }
            };
            #[cfg(not(target_os = "android"))]
            {
                if pixels >= 262_144 {
                    let threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8);
                    if threads > 1 {
                        let px_per = pixels.div_ceil(threads) * 3;
                        std::thread::scope(|scope| {
                            for (sc, dc) in src_slice.chunks(px_per).zip(dst_slice.chunks_mut(px_per)) {
                                scope.spawn(move || run_chunk(sc, dc));
                            }
                        });
                        return 0;
                    }
                }
            }
            run_chunk(src_slice, dst_slice);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            let run_chunk = |s_chunk: &[f32], d_chunk: &mut [u16]| {
                for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.chunks_exact_mut(3)) {
                    let [i0, i1, i2] = still_finish_pixel(
                        sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dp[0] = lut_slice[i0];
                    dp[1] = lut_slice[i1];
                    dp[2] = lut_slice[i2];
                }
            };
            #[cfg(not(target_os = "android"))]
            {
                if pixels >= 262_144 {
                    let threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8);
                    if threads > 1 {
                        let px_per = pixels.div_ceil(threads) * 3;
                        std::thread::scope(|scope| {
                            for (sc, dc) in src_slice.chunks(px_per).zip(dst_slice.chunks_mut(px_per)) {
                                scope.spawn(move || run_chunk(sc, dc));
                            }
                        });
                        return 0;
                    }
                }
            }
            run_chunk(src_slice, dst_slice);
            0
        }
        _ => -1,
    }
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
    let [cx, cy, edge, start, slope, ref_r, boost] = sh;
    if !slope.is_finite() || slope <= 0.0 {
        return -1;
    }
    let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };
    let row_samples = width * 3;

    let shade_gain_at = |dx: f32, dy2: f32| -> f32 {
        let d = (dx * dx + dy2).sqrt();
        let over = (d - start).max(0.0);
        let mut g = 1.0 / (1.0 + over * inv_slope);
        if ref_scale > 1.0 {
            g = (g * ref_scale).min(max_gain);
        }
        g.max(edge)
    };

    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            let run_rows = |y0: usize, s_chunk: &[f32], d_chunk: &mut [u8]| {
                for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, (sp, dp)) in sr.chunks_exact(3).zip(dr.chunks_exact_mut(3)).enumerate() {
                        let sg = shade_gain_at(x as f32 - cx, dy2);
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
            #[cfg(not(target_os = "android"))]
            {
                if height >= 128 && pixels >= 262_144 {
                    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(height);
                    if threads > 1 {
                        let rows_per = height.div_ceil(threads);
                        std::thread::scope(|scope| {
                            for (ti, (sc, dc)) in src_slice.chunks(rows_per * row_samples).zip(dst_slice.chunks_mut(rows_per * row_samples)).enumerate() {
                                let y0 = ti * rows_per;
                                scope.spawn(move || run_rows(y0, sc, dc));
                            }
                        });
                        return 0;
                    }
                }
            }
            run_rows(0, src_slice, dst_slice);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            let run_rows = |y0: usize, s_chunk: &[f32], d_chunk: &mut [u16]| {
                for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, (sp, dp)) in sr.chunks_exact(3).zip(dr.chunks_exact_mut(3)).enumerate() {
                        let sg = shade_gain_at(x as f32 - cx, dy2);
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
            #[cfg(not(target_os = "android"))]
            {
                if height >= 128 && pixels >= 262_144 {
                    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(height);
                    if threads > 1 {
                        let rows_per = height.div_ceil(threads);
                        std::thread::scope(|scope| {
                            for (ti, (sc, dc)) in src_slice.chunks(rows_per * row_samples).zip(dst_slice.chunks_mut(rows_per * row_samples)).enumerate() {
                                let y0 = ti * rows_per;
                                scope.spawn(move || run_rows(y0, sc, dc));
                            }
                        });
                        return 0;
                    }
                }
            }
            run_rows(0, src_slice, dst_slice);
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
}
