use crate::parallel_rows_mut;
#[cfg(test)]
use crate::{call_camera_isp_apply_v1, mars_isp_apply_flipped_v1, mars_isp_still_finish_v1};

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

fn flip_pixels<T: Send>(pixels: &mut [T], width: usize, height: usize, horizontal: bool, vertical: bool) {
    if !vertical {
        if horizontal {
            parallel_rows_mut(pixels, width, height, width * height, 65_536, |_, rows| {
                for row in rows.chunks_exact_mut(width) {
                    row.reverse();
                }
            });
        }
        return;
    }
    let (top, rest) = pixels.split_at_mut(width * (height / 2));
    let (middle, bottom) = rest.split_at_mut(width * (height % 2));
    if horizontal {
        middle.reverse();
    }
    if !top.is_empty() {
        crate::pool::parallel_mirrored_rows(top, bottom, width, |a, b| {
            if horizontal {
                for (left, right) in a.iter_mut().zip(b.iter_mut().rev()) {
                    core::mem::swap(left, right);
                }
            } else {
                for (left, right) in a.chunks_exact_mut(width).zip(b.rchunks_exact_mut(width)) {
                    left.swap_with_slice(right);
                }
            }
        });
    }
}

/// Flip a single writable RGB frame without a second output buffer.
///
/// # Safety
/// The caller must exclusively own an aligned buffer of width * height RGB pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_flip_rgb_inplace_v1(
    data: *mut u8, width: usize, height: usize, hflip: i32, vflip: i32, sample_bytes: usize,
) -> i32 {
    let Some(len) = crate::checked_samples(width, height, 1) else { return -1 };
    match sample_bytes {
        1 => {
            let Some(pixels) = (unsafe { crate::ffi_slice_mut(data.cast::<[u8; 3]>(), len) }) else { return -1 };
            flip_pixels(pixels, width, height, hflip != 0, vflip != 0);
        }
        2 => {
            let Some(pixels) = (unsafe { crate::ffi_slice_mut(data.cast::<[u16; 3]>(), len) }) else { return -1 };
            flip_pixels(pixels, width, height, hflip != 0, vflip != 0);
        }
        _ => return -1,
    }
    0
}

#[cfg(test)]
#[test]
fn inplace_flip_checks_sizes_and_pixel_order() {
    let mut data = [1u16, 2, 3, 4, 5, 6, 7, 8, 9];
    let ptr = data.as_mut_ptr().cast::<u8>();
    unsafe {
        assert_eq!(mars_isp_flip_rgb_inplace_v1(ptr, 3, 1, 1, 0, 2), 0);
        assert_eq!(data, [7, 8, 9, 4, 5, 6, 1, 2, 3]);
        assert_eq!(mars_isp_flip_rgb_inplace_v1(ptr, usize::MAX, 1, 1, 1, 2), -1);
        assert_eq!(mars_isp_flip_rgb_inplace_v1(ptr, 1, 0, 1, 1, 1), -1);
        assert_eq!(mars_isp_flip_rgb_inplace_v1(ptr, 1, 1, 1, 1, 4), -1);
        assert_eq!(mars_isp_flip_rgb_inplace_v1(core::ptr::null_mut(), 1, 1, 1, 1, 1), -1);
    }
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
    if !matches!(sample_bytes, 1 | 2) {
        return -1;
    }
    unsafe { crate::mars_isp_flip_v1(src, dst, width, height, 3, sample_bytes, hflip, vflip) }
}

/// Configurable parameters for `mars_isp_auto_wb_lift_v3` and `mars_isp_auto_wb_lift_u16_v2`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AutoWbConfig {
    pub ring_lo: f32,
    pub ring_hi: f32,
    pub chroma_max: f32,
    pub target_med: f32,
    pub wb_floor: f32,
    pub wb_ceil: f32,
    pub gain_min: f32,
    pub gain_max: f32,
    pub lift_max: f32,
    pub lift_deadband: f32,
    pub luma_floor: f32,
    pub target_samples: u32,
}

impl Default for AutoWbConfig {
    fn default() -> Self {
        Self {
            ring_lo: 0.32,
            ring_hi: 0.78,
            chroma_max: 0.22,
            target_med: 0.16,
            wb_floor: 0.02,
            wb_ceil: 0.90,
            gain_min: 0.01,
            gain_max: 4.0,
            lift_max: 3.5,
            lift_deadband: 1.05,
            luma_floor: 0.004,
            target_samples: 80_000,
        }
    }
}

impl AutoWbConfig {
    fn sanitize(self) -> Self {
        let d = Self::default();
        let ring_lo = if self.ring_lo.is_finite() { self.ring_lo } else { d.ring_lo };
        let ring_hi = if self.ring_hi.is_finite() { self.ring_hi } else { d.ring_hi };
        let chroma_max = if self.chroma_max.is_finite() && self.chroma_max > 0.0 { self.chroma_max } else { d.chroma_max };
        let target_med = if self.target_med.is_finite() && self.target_med > 0.0 { self.target_med } else { d.target_med };
        let wb_floor = if self.wb_floor.is_finite() && self.wb_floor >= 0.0 { self.wb_floor } else { d.wb_floor };
        let wb_ceil = if self.wb_ceil.is_finite() && self.wb_ceil > wb_floor { self.wb_ceil } else { d.wb_ceil };
        let gain_min = if self.gain_min.is_finite() && self.gain_min > 0.0 { self.gain_min } else { d.gain_min };
        let gain_max = if self.gain_max.is_finite() && self.gain_max >= gain_min { self.gain_max } else { d.gain_max.max(gain_min) };
        let lift_max = if self.lift_max.is_finite() && self.lift_max >= 1.0 { self.lift_max } else { d.lift_max };
        let lift_deadband = if self.lift_deadband.is_finite() && self.lift_deadband >= 1.0 { self.lift_deadband } else { d.lift_deadband };
        let luma_floor = if self.luma_floor.is_finite() && self.luma_floor >= 0.0 { self.luma_floor } else { d.luma_floor };
        let target_samples = if self.target_samples >= 1000 { self.target_samples } else { d.target_samples };
        Self {
            ring_lo,
            ring_hi,
            chroma_max,
            target_med,
            wb_floor,
            wb_ceil,
            gain_min,
            gain_max,
            lift_max,
            lift_deadband,
            luma_floor,
            target_samples,
        }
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
    cfg: AutoWbConfig,
    gains: &mut [f32; 3],
) -> f32 {
    let pixels = width * height;
    let tgt_samples = cfg.target_samples as usize;
    let step = if pixels > tgt_samples {
        ((pixels as f32 / tgt_samples as f32).sqrt() as usize).max(1)
    } else {
        1
    };
    let sh = height.div_ceil(step);
    let sw = width.div_ceil(step);
    let cy = (sh.saturating_sub(1)) as f32 * 0.5;
    let cx = (sw.saturating_sub(1)) as f32 * 0.5;
    let rmax = cy.min(cx).max(1.0);
    let full_frame = cfg.ring_lo <= 0.0 && cfg.ring_hi >= 1.0;
    let r2_lo = (cfg.ring_lo.max(0.0) * rmax) * (cfg.ring_lo.max(0.0) * rmax);
    let r2_hi = (cfg.ring_hi.max(cfg.ring_lo) * rmax) * (cfg.ring_hi.max(cfg.ring_lo) * rmax);
    let chroma_thr = f64::from(cfg.chroma_max);
    let tgt_frac = cfg.target_med;
    let floor = (white_level * cfg.luma_floor).max(2.0);

    if compute_wb != 0 {
        let mut sum_r = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut cnt = 0usize;
        let mut neu_r = 0.0f64;
        let mut neu_g = 0.0f64;
        let mut neu_b = 0.0f64;
        let mut neu_cnt = 0usize;
        let wb_floor = (white_level * cfg.wb_floor).max(2.0);
        let wb_ceil = white_level * cfg.wb_ceil;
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
            gains[0] = ((sg / sr) as f32).clamp(cfg.gain_min, cfg.gain_max);
            gains[1] = 1.0;
            gains[2] = ((sg / sb) as f32).clamp(cfg.gain_min, cfg.gain_max);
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
            let g = (target / med.max(1.0)).min(cfg.lift_max);
            if g >= cfg.lift_deadband { g } else { 1.0 }
        }
    }
}

/// Compute gray-world WB gains and dim-lift gain using full `AutoWbConfig`.
///
/// # Safety
/// `rgb` must be valid and aligned for `width * height * 3` `f32` values.
/// `cfg` may be null (uses defaults) or point to a valid `AutoWbConfig`.
#[allow(clippy::too_many_arguments)]
unsafe fn auto_wb_lift_ffi<S: Copy>(
    rgb: *const S,
    to_f32: fn(S) -> f32,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    cfg: *const AutoWbConfig,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    if matrix.is_null()
        || in_out_gains.is_null()
        || out_lift.is_null()
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, 3) else {
        return -1;
    };
    let Some(src) = (unsafe { crate::ffi_slice(rgb, samples) }) else {
        return -1;
    };
    let config = if cfg.is_null() {
        AutoWbConfig::default()
    } else {
        unsafe { *cfg }.sanitize()
    };
    let m = unsafe { *matrix };
    let mut gains = unsafe { *in_out_gains };
    let lift = auto_wb_lift_impl(
        src, to_f32, width, height, m, use_ccm, white_level, compute_wb, config, &mut gains,
    );
    unsafe {
        *in_out_gains = gains;
        *out_lift = lift;
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_v3(
    rgb: *const f32,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    cfg: *const AutoWbConfig,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    unsafe {
        auto_wb_lift_ffi(
            rgb, |v| v, width, height, matrix, use_ccm, white_level, compute_wb, cfg, in_out_gains, out_lift,
        )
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
    let cfg = AutoWbConfig {
        ring_lo,
        ring_hi,
        chroma_max,
        target_med,
        ..AutoWbConfig::default()
    };
    unsafe {
        mars_isp_auto_wb_lift_v3(
            rgb, width, height, matrix, use_ccm, white_level, compute_wb, &cfg, in_out_gains, out_lift,
        )
    }
}

/// Estimate WB and lift directly on packed RGB8 samples.
/// # Safety
/// Same contracts as the u16 version, with width * height * 3 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_u8_v1(
    rgb: *const u8,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    cfg: *const AutoWbConfig,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    unsafe {
        auto_wb_lift_ffi(
            rgb, f32::from, width, height, matrix, use_ccm, white_level, compute_wb, cfg, in_out_gains, out_lift,
        )
    }
}

/// Zero-alloc `uint16` version of `mars_isp_auto_wb_lift_v3`.
///
/// # Safety
/// `rgb` must be valid and aligned for `width * height * 3` `u16` values.
/// `cfg` may be null (uses defaults) or point to a valid `AutoWbConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_auto_wb_lift_u16_v2(
    rgb: *const u16,
    width: usize,
    height: usize,
    matrix: *const [f32; 9],
    use_ccm: i32,
    white_level: f32,
    compute_wb: i32,
    cfg: *const AutoWbConfig,
    in_out_gains: *mut [f32; 3],
    out_lift: *mut f32,
) -> i32 {
    unsafe {
        auto_wb_lift_ffi(
            rgb, f32::from, width, height, matrix, use_ccm, white_level, compute_wb, cfg, in_out_gains, out_lift,
        )
    }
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
    let cfg = AutoWbConfig {
        ring_lo,
        ring_hi,
        chroma_max,
        target_med,
        ..AutoWbConfig::default()
    };
    unsafe {
        mars_isp_auto_wb_lift_u16_v2(
            rgb, width, height, matrix, use_ccm, white_level, compute_wb, &cfg, in_out_gains, out_lift,
        )
    }
}

/// Compute single-pass frame statistics `[min, max, mean, clipped_pct, focus_tenengrad]`
/// with configurable `clip_frac` (<=0 -> 0.98) and `step` (0 -> auto).
///
/// # Safety
/// `buf` must be valid for `width * height * channels * sample_bytes`; `out_stats` for 5 `f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_frame_stats_v2(
    buf: *const u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    white_level: f32,
    clip_frac: f32,
    step_in: usize,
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
    let cf = if clip_frac.is_finite() && clip_frac > 0.0 { clip_frac } else { 0.98 };
    let clip_thr = wl * cf;
    let step = if step_in > 0 { step_in } else if pixels > 250_000 { 2 } else { 1 };

    fn stats_typed<T: Copy + Sync>(
        s: &[T],
        to_f32: impl Fn(T) -> f32 + Sync,
        w: usize,
        h: usize,
        ch: usize,
        clip_thr: f32,
        step: usize,
    ) -> [f32; 5] {
        let stride = w * ch;
        let scan_range = |y_start: usize, y_end: usize| -> (f32, f32, f64, usize, f64, usize) {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            let mut sum = 0.0f64;
            let mut clipped = 0usize;
            let mut grad_sum = 0.0f64;
            let mut grad_cnt = 0usize;
            let first_y = if y_start <= 1 {
                1
            } else {
                let rem = (y_start - 1) % step;
                if rem == 0 { y_start } else { y_start + (step - rem) }
            };
            let end_y = y_end.min(h - 1);
            let mut y = first_y;
            while y < end_y {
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
                y += step;
            }
            (mn, mx, sum, clipped, grad_sum, grad_cnt)
        };

        let threads = crate::parallel_threads(h, w * h, 131_072);
        let (mn, mx, sum, clipped, grad_sum, grad_cnt) = if threads > 1 {
            let rows_per = (h - 2).div_ceil(threads).max(1);
            let n_chunks = (h - 2).div_ceil(rows_per);
            let acc = std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0usize, 0.0f64, 0usize));
            crate::parallel_for(n_chunks, threads, |t| {
                let y0 = 1 + t * rows_per;
                let y1 = (y0 + rows_per).min(h - 1);
                let p = scan_range(y0, y1);
                let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
                if p.0 < g.0 { g.0 = p.0; }
                if p.1 > g.1 { g.1 = p.1; }
                g.2 += p.2;
                g.3 += p.3;
                g.4 += p.4;
                g.5 += p.5;
            });
            acc.into_inner().unwrap_or_else(|e| e.into_inner())
        } else {
            scan_range(1, h - 1)
        };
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
            stats_typed(s, f32::from, width, height, channels, clip_thr, step)
        }
        2 if samples <= isize::MAX as usize / core::mem::size_of::<u16>() && buf.cast::<u16>().is_aligned() => {
            let s = unsafe { core::slice::from_raw_parts(buf.cast::<u16>(), samples) };
            stats_typed(s, f32::from, width, height, channels, clip_thr, step)
        }
        _ => return -1,
    };
    unsafe { *out_stats = res };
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
    unsafe {
        mars_isp_frame_stats_v2(
            buf, width, height, channels, sample_bytes, white_level, 0.98, 0, out_stats,
        )
    }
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

/// Neutralize sensor-clipped pixels with configurable `green_frac` (<=0 -> 0.98) in-place.
/// Supports `sample_bytes` = 2 (`u16`) or 4 (`f32`).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_neutralize_clipped_v2(
    rgb: *mut u8,
    width: usize,
    height: usize,
    white_level: f32,
    gains: *const [f32; 3],
    green_frac: f32,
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
    let clip = super::still_finish::Clip::new(unsafe { *gains }, white_level, green_frac);
    let row_elems = width * 3;

    fn run_typed<T: Copy + Send + Sync>(
        buf: &mut [T],
        height: usize,
        pixels: usize,
        row_elems: usize,
        clip: super::still_finish::Clip,
        to_f32: impl Fn(T) -> f32 + Sync,
        from_f32: impl Fn(f32) -> T + Sync,
    ) {
        parallel_rows_mut(buf, row_elems, height, pixels, 131_072, |_, chunk| {
            for px in chunk.as_chunks_mut::<3>().0 {
                let values = [to_f32(px[0]), to_f32(px[1]), to_f32(px[2])];
                if let Some(neutral) = clip.correct(values) {
                    *px = neutral.map(&from_f32);
                }
            }
        });
    }

    match sample_bytes {
        2 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<u16>(), samples) }) else { return -1; };
            run_typed(
                buf, height, pixels, row_elems, clip,
                f32::from,
                |v| (v + 0.5).clamp(0.0, 65535.0) as u16,
            );
            0
        }
        4 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<f32>(), samples) }) else { return -1; };
            run_typed(
                buf, height, pixels, row_elems, clip,
                |v| v,
                |v| v,
            );
            0
        }
        _ => -1,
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
    unsafe {
        mars_isp_neutralize_clipped_v2(rgb, width, height, white_level, gains, 0.98, sample_bytes)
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
    fn packed_finish_matches_unrounded_neutralization() {
        let gains = [1.73, 1.0, 0.81];
        let matrix = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let src: [u8; 51] = core::array::from_fn(|i| (i * 43 + 97) as u8);
        let mut floats = src.map(f32::from);
        let lut: [u8; 256] = core::array::from_fn(|i| i as u8);
        let mut actual = [0; 51];
        let mut expected = [0; 51];
        unsafe {
            assert_eq!(mars_isp_neutralize_clipped_v2(floats.as_mut_ptr().cast(), 17, 1, 255.,
                                                       &gains, 0.5, 4), 0);
            assert_eq!(crate::mars_isp_still_finish_v3(floats.as_ptr(), expected.as_mut_ptr(),
                17, 1, &gains, &matrix, 1, 0.6, 255., 0.7, core::ptr::null(), lut.as_ptr(), 256, 1), 0);
            assert_eq!(crate::mars_isp_still_finish_packed_v1(src.as_ptr(), actual.as_mut_ptr(),
                17, 1, &gains, &matrix, 1, 0.6, 255., 0.7, core::ptr::null(), lut.as_ptr(), 256, 1, 1, 1, 0.5), 0);
        }
        assert_eq!(actual, expected);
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
