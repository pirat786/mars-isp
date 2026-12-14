#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn black_level_u16_avx2(chunk: &mut [u16], pedestal: f32, wl: f32, scale: f32) -> usize {
    use core::arch::x86_64::*;
    let len = chunk.len();
    let ped_v = _mm256_set1_ps(pedestal);
    let wl_v = _mm256_set1_ps(wl);
    let scale_v = _mm256_set1_ps(scale);
    let zero_v = _mm256_setzero_ps();
    let max_u16_v = _mm256_set1_ps(65535.0);
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let u16_8 = _mm_loadu_si128(chunk.as_ptr().add(i).cast());
            let f8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(u16_8));
            let sub = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(f8, ped_v), zero_v), wl_v);
            let res = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(sub, scale_v), zero_v), max_u16_v);
            let i32_8 = _mm256_cvtps_epi32(res);
            let lo = _mm256_castsi256_si128(i32_8);
            let hi = _mm256_extracti128_si256::<1>(i32_8);
            let packed = _mm_packus_epi32(lo, hi);
            _mm_storeu_si128(chunk.as_mut_ptr().add(i).cast(), packed);
        }
        i += 8;
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn black_level_u16_neon(chunk: &mut [u16], pedestal: f32, wl: f32, scale: f32) -> usize {
    use core::arch::aarch64::*;
    let len = chunk.len();
    unsafe {
        let ped_v = vdupq_n_f32(pedestal);
        let wl_v = vdupq_n_f32(wl);
        let scale_v = vdupq_n_f32(scale);
        let zero_v = vdupq_n_f32(0.0);
        let max_u16_v = vdupq_n_f32(65535.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let v16 = vld1q_u16(chunk.as_ptr().add(i));
            let lo_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v16)));
            let hi_f = vcvtq_f32_u32(vmovl_high_u16(v16));
            let lo_s = vminq_f32(vmaxq_f32(vsubq_f32(lo_f, ped_v), zero_v), wl_v);
            let hi_s = vminq_f32(vmaxq_f32(vsubq_f32(hi_f, ped_v), zero_v), wl_v);
            let lo_r = vminq_f32(vmaxq_f32(vmulq_f32(lo_s, scale_v), zero_v), max_u16_v);
            let hi_r = vminq_f32(vmaxq_f32(vmulq_f32(hi_s, scale_v), zero_v), max_u16_v);
            let lo_u = vqmovn_u32(vcvtnq_u32_f32(lo_r));
            let hi_u = vqmovn_u32(vcvtnq_u32_f32(hi_r));
            vst1q_u16(chunk.as_mut_ptr().add(i), vcombine_u16(lo_u, hi_u));
            i += 8;
        }
        i
    }
}

/// Subtract a percentage black-level pedestal from a 2D `u8`/`u16` plane in-place and rescale to `white_level`.
///
/// # Safety
/// `buf` must be valid and aligned for `width * height * sample_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_black_level_v1(
    buf: *mut u8,
    width: usize,
    height: usize,
    black_pct: f32,
    white_level: f32,
    sample_bytes: usize,
) -> i32 {
    if buf.is_null() || width == 0 || height == 0 || !black_pct.is_finite() || !white_level.is_finite() {
        return -1;
    }
    if black_pct <= 0.0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let wl = white_level.max(1.0);
    let pedestal = wl * (black_pct / 100.0);
    let scale = wl / (wl - pedestal).max(1.0);
    match sample_bytes {
        1 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf, pixels) }) else { return -1; };
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let v = ((i as f32 - pedestal).clamp(0.0, wl) * scale).round();
                *slot = v.clamp(0.0, 255.0) as u8;
            }
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                for px in chunk.iter_mut() {
                    *px = lut[*px as usize];
                }
            });
            0
        }
        2 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf.cast::<u16>(), pixels) }) else { return -1; };
            let use_avx2 = crate::has_avx2();
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                let i = crate::simd_dispatch!(
                    use_avx2;
                    avx2 => unsafe { black_level_u16_avx2(chunk, pedestal, wl, scale) },
                    neon => unsafe { black_level_u16_neon(chunk, pedestal, wl, scale) },
                    fallback => 0usize,
                );
                for px in &mut chunk[i..] {
                    let v = ((f32::from(*px) - pedestal).clamp(0.0, wl) * scale).round();
                    *px = v.clamp(0.0, 65535.0) as u16;
                }
            });
            0
        }
        _ => -1,
    }
}

type Histograms = ([Vec<u32>; 4], [Vec<u32>; 4]);

struct RimScan {
    width: usize,
    offsets: [(usize, usize); 4],
    cx: f32,
    cy: f32,
    rim_r2: f32,
    hi_rim: f32,
    hi_fallback: f32,
}

impl RimScan {
    // Visit each Bayer phase in row order, excluding an incomplete final cell.
    fn visit<T: crate::SampleConvert>(
        &self, raw: &[T], pairs: core::ops::Range<usize>,
        mut record: impl FnMut(usize, f32, bool, bool),
    ) {
        for py in pairs {
            for (ch, &(row, col)) in self.offsets.iter().enumerate() {
                let y = py * 2 + row;
                let dy = y as f32 - self.cy;
                let line = &raw[y * self.width..][..self.width];
                for x in (col..(self.width & !1)).step_by(2) {
                    let v = line[x].to_f32();
                    if v > 0.0 && v < self.hi_rim {
                        let dx = x as f32 - self.cx;
                        record(ch, v, dy * dy + dx * dx >= self.rim_r2, v < self.hi_fallback);
                    }
                }
            }
        }
    }

    fn integer_levels<T: crate::SampleConvert>(&self, raw: &[T], pct: f32, cap: f32) -> [f32; 4] {
        let pair_rows = raw.len() / self.width / 2;
        let threads = crate::parallel_threads(pair_rows, raw.len(), 65_536);
        let bins = (self.hi_rim.ceil() as usize).clamp(1, 65_535) + 1;
        let scan_pairs = |start, stop| {
            let mut rim = std::array::from_fn(|_| vec![0u32; bins]);
            let mut fallback = std::array::from_fn(|_| vec![0u32; bins]);
            self.visit(raw, start..stop, |ch, value, outer, dark| {
                if outer { rim[ch][value as usize] += 1; }
                if dark { fallback[ch][value as usize] += 1; }
            });
            (rim, fallback)
        };

        let (rim_hist, fb_hist) = if threads > 1 && pair_rows >= 64 {
            let chunk = pair_rows.div_ceil(threads);
            let n_chunks = pair_rows.div_ceil(chunk);
            let acc: std::sync::Mutex<Option<Histograms>> = std::sync::Mutex::new(None);
            crate::parallel_for(n_chunks, threads, |t| {
                let py0 = t * chunk;
                let py1 = (py0 + chunk).min(pair_rows);
                let (r_p, f_p) = scan_pairs(py0, py1);
                if let Ok(mut guard) = acc.lock() {
                    if let Some((ref mut r_acc, ref mut f_acc)) = *guard {
                        for ch in 0..4 {
                            for (a, &b) in r_acc[ch].iter_mut().zip(r_p[ch].iter()) {
                                *a += b;
                            }
                            for (a, &b) in f_acc[ch].iter_mut().zip(f_p[ch].iter()) {
                                *a += b;
                            }
                        }
                    } else {
                        *guard = Some((r_p, f_p));
                    }
                }
            });
            acc.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| scan_pairs(0, pair_rows))
        } else {
            scan_pairs(0, pair_rows)
        };

        std::array::from_fn(|ch| {
            let count: usize = rim_hist[ch].iter().map(|&v| v as usize).sum();
            let bins = if count >= 32 { &rim_hist[ch] } else { &fb_hist[ch] };
            hist_percentile(bins, pct, cap)
        })
    }

    fn float_levels(&self, raw: &[f32], pct: f32, cap: f32) -> [f32; 4] {
        let mut rim_samples: [Vec<f32>; 4] = Default::default();
        let mut fb_samples: [Vec<f32>; 4] = Default::default();
        self.visit(raw, 0..raw.len() / self.width / 2, |ch, value, outer, dark| {
            if outer { rim_samples[ch].push(value); }
            if dark { fb_samples[ch].push(value); }
        });
        let mut levels = [0.; 4];
        for ch_idx in 0..4 {
            let buf = if rim_samples[ch_idx].len() >= 32 {
                &mut rim_samples[ch_idx]
            } else {
                &mut fb_samples[ch_idx]
            };
            if buf.len() < 16 {
                levels[ch_idx] = 0.0;
                continue;
            }
            let n = buf.len();
            let pos = pct * (n - 1) as f32;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f32;
            buf.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
            let v_lo = buf[lo];
            let v_hi = if hi > lo {
                buf[lo + 1..].iter().copied().fold(f32::INFINITY, f32::min)
            } else {
                v_lo
            };
            let est = v_lo + frac * (v_hi - v_lo);
            levels[ch_idx] = est.clamp(0.0, cap);
        }
        levels
    }
}

fn hist_percentile(hist: &[u32], pct: f32, cap: f32) -> f32 {
    let total: usize = hist.iter().map(|&c| c as usize).sum();
    if total < 16 {
        return 0.0;
    }
    let pos = pct * (total - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(total - 1);
    let frac = pos - lo as f32;
    let mut acc = 0usize;
    let mut v_lo = 0usize;
    let mut v_hi = 0usize;
    let mut got_lo = false;
    for (val, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += cnt as usize;
        if !got_lo && acc > lo {
            v_lo = val;
            got_lo = true;
        }
        if acc > hi {
            v_hi = val;
            break;
        }
    }
    (v_lo as f32 + frac * (v_hi - v_lo) as f32).clamp(0.0, cap)
}

/// Estimate 4 CFA channel black levels `(R, Gr, Gb, B)` with configurable rim/thresholds/percentile.
///
/// `dtype_code`: `0 = u8`, `1 = u16`, `2 = f32`.
/// `pattern`: `0 = RGGB`, `1 = BGGR`, `2 = GRBG`, `3 = GBRG`.
/// `rim_frac`: `<= 0.0` samples full frame; `!finite` defaults to `0.90`.
///
/// # Safety
/// `raw` must be valid for `w * h` elements and `out_levels` for 4 `f32` values.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mars_isp_estimate_cfa_black_v2(
    raw: *const u8,
    w: usize,
    h: usize,
    dtype_code: u32,
    pattern: u32,
    white_level: f32,
    max_dn8: f32,
    skip_dn8: f32,
    rim_frac: f32,
    hi_rim_frac: f32,
    hi_fb_frac: f32,
    percentile: f32,
    out_levels: *mut f32,
) -> i32 {
    if raw.is_null() || out_levels.is_null() || w < 2 || h < 2 || !white_level.is_finite() || white_level <= 0.0 {
        return -1;
    }
    let Some(pixels) = w.checked_mul(h) else {
        return -1;
    };
    let even_h = h & !1;
    let even_w = w & !1;
    let cy = (even_h as f32 - 1.0) * 0.5;
    let cx = (even_w as f32 - 1.0) * 0.5;
    let rmax = cy.min(cx).max(1.0);
    let rf = if rim_frac.is_finite() { rim_frac } else { 0.90 };
    let rim_r2 = if rf > 0.0 { (rf * rmax) * (rf * rmax) } else { 0.0 };
    let hrf = if hi_rim_frac.is_finite() && hi_rim_frac > 0.0 { hi_rim_frac } else { 0.15 };
    let hff = if hi_fb_frac.is_finite() && hi_fb_frac > 0.0 { hi_fb_frac } else { 0.08 };
    let pct = if percentile.is_finite() && percentile > 0.0 && percentile < 1.0 { percentile } else { 0.05 };
    let hi_rim = white_level * hrf;
    let hi_fallback = white_level * hff;
    let cap = (max_dn8 * white_level / 255.0).max(0.0);
    let skip = (skip_dn8 * white_level / 255.0).max(0.0);

    let offsets = crate::bayer::cfa_offsets(pattern as usize).unwrap_or(crate::bayer::CFA_OFFSETS[0]);

    let scan = RimScan { width: w, offsets, cx, cy, rim_r2, hi_rim, hi_fallback };
    let levels = match dtype_code {
        0 => unsafe { crate::ffi_slice(raw, pixels) }.map(|s| scan.integer_levels(s, pct, cap)),
        1 => unsafe { crate::ffi_slice(raw.cast::<u16>(), pixels) }.map(|s| scan.integer_levels(s, pct, cap)),
        2 => unsafe { crate::ffi_slice(raw.cast::<f32>(), pixels) }.map(|s| scan.float_levels(s, pct, cap)),
        _ => None,
    };
    let Some(mut levels) = levels else { return -1 };
    let max_l = levels.iter().copied().fold(0.0f32, f32::max);
    if max_l < skip {
        levels = [0.0; 4];
    }
    unsafe {
        std::ptr::copy_nonoverlapping(levels.as_ptr(), out_levels, 4);
    }
    0
}

/// Estimate 4 CFA channel black levels `(R, Gr, Gb, B)` from the dark outer rim (`>= 0.90 * rmax`).
///
/// # Safety
/// `raw` must be valid for `w * h` elements and `out_levels` for 4 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_estimate_cfa_black_v1(
    raw: *const u8,
    w: usize,
    h: usize,
    dtype_code: u32,
    pattern: u32,
    white_level: f32,
    max_dn8: f32,
    skip_dn8: f32,
    out_levels: *mut f32,
) -> i32 {
    unsafe {
        mars_isp_estimate_cfa_black_v2(
            raw, w, h, dtype_code, pattern, white_level, max_dn8, skip_dn8, 0.90, 0.15, 0.08, 0.05, out_levels,
        )
    }
}
