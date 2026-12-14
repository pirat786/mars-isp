use core::{mem::size_of, slice};
use super::clamp_idx;
use super::defringe_simd::*;

const DEFRINGE_CONTRAST_LO: f32 = 0.12;
const DEFRINGE_CONTRAST_HI: f32 = 0.30;
const DEFRINGE_BRIGHT_LO: f32 = 0.35;
const DEFRINGE_BRIGHT_SPAN: f32 = 0.20;
const DEFRINGE_SOBEL_GAIN: f32 = 4.0;
const DEFRINGE_BAND_ROWS: usize = 32;
const DEFRINGE_LUMA_SHIFT: f32 = 0.704;
const DEFRINGE_MAX_FRAC: f32 = 0.12;

/// Configurable parameters for `mars_isp_defringe_v2`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DefringeConfig {
    pub contrast_lo: f32,
    pub contrast_hi: f32,
    pub bright_lo: f32,
    pub bright_span: f32,
    pub sobel_gain: f32,
    pub luma_shift: f32,
    pub max_frac: f32,
}

impl Default for DefringeConfig {
    fn default() -> Self {
        Self {
            contrast_lo: DEFRINGE_CONTRAST_LO,
            contrast_hi: DEFRINGE_CONTRAST_HI,
            bright_lo: DEFRINGE_BRIGHT_LO,
            bright_span: DEFRINGE_BRIGHT_SPAN,
            sobel_gain: DEFRINGE_SOBEL_GAIN,
            luma_shift: DEFRINGE_LUMA_SHIFT,
            max_frac: DEFRINGE_MAX_FRAC,
        }
    }
}

impl DefringeConfig {
    fn sanitize(self) -> Self {
        let d = Self::default();
        let contrast_lo = if self.contrast_lo.is_finite() && self.contrast_lo >= 0.0 {
            self.contrast_lo
        } else {
            d.contrast_lo
        };
        let contrast_hi = if self.contrast_hi.is_finite() && self.contrast_hi > contrast_lo {
            self.contrast_hi
        } else {
            contrast_lo + (d.contrast_hi - d.contrast_lo)
        };
        let bright_lo = if self.bright_lo.is_finite() && self.bright_lo >= 0.0 {
            self.bright_lo
        } else {
            d.bright_lo
        };
        let bright_span = if self.bright_span.is_finite() && self.bright_span > 0.0 {
            self.bright_span
        } else {
            d.bright_span
        };
        let sobel_gain = if self.sobel_gain.is_finite() && self.sobel_gain > 0.0 {
            self.sobel_gain
        } else {
            d.sobel_gain
        };
        let luma_shift = if self.luma_shift.is_finite() && self.luma_shift >= 0.0 {
            self.luma_shift
        } else {
            d.luma_shift
        };
        let max_frac = if self.max_frac.is_finite() && self.max_frac > 0.0 {
            self.max_frac
        } else {
            d.max_frac
        };
        Self {
            contrast_lo,
            contrast_hi,
            bright_lo,
            bright_span,
            sobel_gain,
            luma_shift,
            max_frac,
        }
    }
}


// One band per worker. Only retain common widths, never a full frame.
struct FusedBand {
    width: usize,
    sw: usize,
    df: DefringeScratch,
    chroma: super::chroma_denoise::ChromaRowScratch,
    rgb: Vec<u8>,
}

thread_local! {
    static FUSED_BAND: std::cell::Cell<Option<FusedBand>> = const { std::cell::Cell::new(None) };
}

struct DefringeScratch {
    lum: Vec<f32>,
    m_buf: Vec<f32>,
    edge: Vec<f32>,
    hmax3: Vec<f32>,
    hmax5: Vec<f32>,
    shifts: Vec<f32>,
}

impl DefringeScratch {
    fn new(max_bh: usize, sub_rows: usize, bw: usize) -> Self {
        let n = max_bh * bw;
        Self {
            lum: vec![0.0; n],
            m_buf: vec![0.0; n],
            edge: vec![0.0; n],
            hmax3: vec![0.0; n],
            hmax5: vec![0.0; n],
            shifts: vec![0.0; sub_rows * bw],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_defringe_band(
    bw: usize,
    bh: usize,
    y0: usize,
    y1: usize,
    a: usize,
    top: f32,
    strength: f32,
    cfg: DefringeConfig,
    sc: &mut DefringeScratch,
) -> bool {
    let n = bh * bw;
    let lum = &sc.lum[..n];

    let edge = &mut sc.edge[..n];
    edge.fill(0.0);
    let inv_gain = 1.0 / (cfg.sobel_gain * top);
    let inv_span = 1.0 / (cfg.contrast_hi - cfg.contrast_lo);
    let mut any_edge = false;
    #[allow(unused_variables)]
    let has_avx2 = crate::has_avx2();

    for y in 0..bh {
        let ym = clamp_idx(y as isize - 1, bh);
        let yp = clamp_idx(y as isize + 1, bh);
        let rt = &lum[ym * bw..(ym + 1) * bw];
        let rm = &lum[y * bw..(y + 1) * bw];
        let rb = &lum[yp * bw..(yp + 1) * bw];
        let e_row = &mut edge[y * bw..(y + 1) * bw];
        if bw > 2 {
            let mut gx = (rt[1] + 2.0 * rm[1] + rb[1]) - (rt[0] + 2.0 * rm[0] + rb[0]);
            let mut gy = (rb[0] + 2.0 * rb[0] + rb[1]) - (rt[0] + 2.0 * rt[0] + rt[1]);
            let e0 = ((gx * gx + gy * gy).sqrt() * inv_gain - cfg.contrast_lo) * inv_span;
            if e0 > 0.0 {
                any_edge = true;
                e_row[0] = e0.min(1.0);
            }
            #[allow(unused_mut)]
            let mut x_tail = 1usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 10 && has_avx2 {
                let (xt, any) = unsafe { sobel_row_avx2(rt, rm, rb, e_row, bw, cfg.contrast_lo, inv_gain, inv_span) };
                x_tail = xt;
                if any {
                    any_edge = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 6 {
                let (xt, any) = unsafe { sobel_row_neon(rt, rm, rb, e_row, bw, cfg.contrast_lo, inv_gain, inv_span) };
                x_tail = xt;
                if any {
                    any_edge = true;
                }
            }
            for x in x_tail..bw - 1 {
                let gxx = (rt[x + 1] + 2.0 * rm[x + 1] + rb[x + 1]) - (rt[x - 1] + 2.0 * rm[x - 1] + rb[x - 1]);
                let gyy = (rb[x - 1] + 2.0 * rb[x] + rb[x + 1]) - (rt[x - 1] + 2.0 * rt[x] + rt[x + 1]);
                let e = ((gxx * gxx + gyy * gyy).sqrt() * inv_gain - cfg.contrast_lo) * inv_span;
                if e > 0.0 {
                    any_edge = true;
                    e_row[x] = e.min(1.0);
                }
            }
            let lx = bw - 1;
            gx = (rt[lx] + 2.0 * rm[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rm[lx - 1] + rb[lx - 1]);
            gy = (rb[lx - 1] + 2.0 * rb[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rt[lx] + rt[lx]);
            let el = ((gx * gx + gy * gy).sqrt() * inv_gain - cfg.contrast_lo) * inv_span;
            if el > 0.0 {
                any_edge = true;
                e_row[lx] = el.min(1.0);
            }
        } else {
            for x in 0..bw {
                let xm = clamp_idx(x as isize - 1, bw);
                let xp = clamp_idx(x as isize + 1, bw);
                let gx = (rt[xp] + 2.0 * rm[xp] + rb[xp]) - (rt[xm] + 2.0 * rm[xm] + rb[xm]);
                let gy = (rb[xm] + 2.0 * rb[x] + rb[xp]) - (rt[xm] + 2.0 * rt[x] + rt[xp]);
                let e = ((gx * gx + gy * gy).sqrt() * inv_gain - cfg.contrast_lo) * inv_span;
                if e > 0.0 {
                    any_edge = true;
                    e_row[x] = e.min(1.0);
                }
            }
        }
    }
    if !any_edge {
        return false;
    }

    // Separable 5x5 ellipse dilation (|dx| + |dy| <= 3)
    let hmax3 = &mut sc.hmax3[..n];
    let hmax5 = &mut sc.hmax5[..n];
    for y in 0..bh {
        let er = &edge[y * bw..(y + 1) * bw];
        let h3 = &mut hmax3[y * bw..(y + 1) * bw];
        let h5 = &mut hmax5[y * bw..(y + 1) * bw];
        if bw > 4 {
            for x in 0..2 {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
            #[allow(unused_mut)]
            let mut x_tail = 2usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 12 && has_avx2 {
                x_tail = unsafe { defringe_hmax35_row_avx2(er, h3, h5, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 8 {
                x_tail = unsafe { defringe_hmax35_row_neon(er, h3, h5, bw) };
            }
            for x in x_tail..bw - 2 {
                let m3 = er[x - 1].max(er[x]).max(er[x + 1]);
                h3[x] = m3;
                h5[x] = m3.max(er[x - 2]).max(er[x + 2]);
            }
            for x in bw - 2..bw {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
        } else {
            for x in 0..bw {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
        }
    }
    let dil = &mut sc.edge[..n];
    for y in 0..bh {
        let ym2 = clamp_idx(y as isize - 2, bh);
        let ym1 = clamp_idx(y as isize - 1, bh);
        let yp1 = clamp_idx(y as isize + 1, bh);
        let yp2 = clamp_idx(y as isize + 2, bh);
        let r_m2 = &hmax3[ym2 * bw..(ym2 + 1) * bw];
        let r_m1 = &hmax5[ym1 * bw..(ym1 + 1) * bw];
        let r_0 = &hmax5[y * bw..(y + 1) * bw];
        let r_p1 = &hmax5[yp1 * bw..(yp1 + 1) * bw];
        let r_p2 = &hmax3[yp2 * bw..(yp2 + 1) * bw];
        let d_row = &mut dil[y * bw..(y + 1) * bw];
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if bw >= 8 && has_avx2 {
            x_tail = unsafe { defringe_vmax5_row_avx2(r_m2, r_m1, r_0, r_p1, r_p2, d_row, bw) };
        }
        #[cfg(target_arch = "aarch64")]
        if bw >= 4 {
            x_tail = unsafe { defringe_vmax5_row_neon(r_m2, r_m1, r_0, r_p1, r_p2, d_row, bw) };
        }
        for x in x_tail..bw {
            d_row[x] = r_m2[x].max(r_m1[x]).max(r_0[x]).max(r_p1[x]).max(r_p2[x]);
        }
    }

    // Separable Gaussian blur sigma=1.5 (radius 4)
    const KERNEL: [f32; 9] = [
        0.007614, 0.036075, 0.109586, 0.213445, 0.266560, 0.213445, 0.109586, 0.036075, 0.007614,
    ];
    let tmp = &mut sc.hmax3[..n];
    for y in 0..bh {
        let s_row = &dil[y * bw..(y + 1) * bw];
        let t_row = &mut tmp[y * bw..(y + 1) * bw];
        if bw > 8 {
            for x in 0..4 {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
            #[allow(unused_mut)]
            let mut x_tail = 4usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 16 && has_avx2 {
                x_tail = unsafe { defringe_gauss_h9_row_avx2(s_row, t_row, &KERNEL, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 12 {
                x_tail = unsafe { defringe_gauss_h9_row_neon(s_row, t_row, &KERNEL, bw) };
            }
            for x in x_tail..bw - 4 {
                t_row[x] = s_row[x - 4] * KERNEL[0]
                    + s_row[x - 3] * KERNEL[1]
                    + s_row[x - 2] * KERNEL[2]
                    + s_row[x - 1] * KERNEL[3]
                    + s_row[x] * KERNEL[4]
                    + s_row[x + 1] * KERNEL[5]
                    + s_row[x + 2] * KERNEL[6]
                    + s_row[x + 3] * KERNEL[7]
                    + s_row[x + 4] * KERNEL[8];
            }
            for x in bw - 4..bw {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
        } else {
            for x in 0..bw {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
        }
    }

    // Separable 9x9 max for near_bright
    let lum_hmax = &mut sc.hmax5[..n];
    for y in 0..bh {
        let l_row = &lum[y * bw..(y + 1) * bw];
        let h_row = &mut lum_hmax[y * bw..(y + 1) * bw];
        if bw > 8 {
            for x in 0..4 {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
            #[allow(unused_mut)]
            let mut x_tail = 4usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 16 && has_avx2 {
                x_tail = unsafe { defringe_hmax9_row_avx2(l_row, h_row, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 12 {
                x_tail = unsafe { defringe_hmax9_row_neon(l_row, h_row, bw) };
            }
            for x in x_tail..bw - 4 {
                h_row[x] = l_row[x - 4]
                    .max(l_row[x - 3])
                    .max(l_row[x - 2])
                    .max(l_row[x - 1])
                    .max(l_row[x])
                    .max(l_row[x + 1])
                    .max(l_row[x + 2])
                    .max(l_row[x + 3])
                    .max(l_row[x + 4]);
            }
            for x in bw - 4..bw {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
        } else {
            for x in 0..bw {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
        }
    }

    let limit = cfg.max_frac * top;
    let inv_limit = 1.0 / limit;
    let inv_bright_span = 1.0 / cfg.bright_span;
    let inv_top = 1.0 / top;
    let scale_k = strength / (1.0 + cfg.luma_shift);

    let m_buf = &sc.m_buf[..n];
    let tmp = &sc.hmax3[..n];
    let lum_hmax = &sc.hmax5[..n];
    let out_shifts = &mut sc.shifts[..(y1 - y0) * bw];

    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let m_row = &m_buf[by * bw..(by + 1) * bw];
        let s_row = &mut out_shifts[local_y * bw..(local_y + 1) * bw];
        let ym4 = clamp_idx(by as isize - 4, bh);
        let ym3 = clamp_idx(by as isize - 3, bh);
        let ym2 = clamp_idx(by as isize - 2, bh);
        let ym1 = clamp_idx(by as isize - 1, bh);
        let yp1 = clamp_idx(by as isize + 1, bh);
        let yp2 = clamp_idx(by as isize + 2, bh);
        let yp3 = clamp_idx(by as isize + 3, bh);
        let yp4 = clamp_idx(by as isize + 4, bh);
        let t0 = &tmp[ym4 * bw..(ym4 + 1) * bw];
        let t1 = &tmp[ym3 * bw..(ym3 + 1) * bw];
        let t2 = &tmp[ym2 * bw..(ym2 + 1) * bw];
        let t3 = &tmp[ym1 * bw..(ym1 + 1) * bw];
        let t4 = &tmp[by * bw..(by + 1) * bw];
        let t5 = &tmp[yp1 * bw..(yp1 + 1) * bw];
        let t6 = &tmp[yp2 * bw..(yp2 + 1) * bw];
        let t7 = &tmp[yp3 * bw..(yp3 + 1) * bw];
        let t8 = &tmp[yp4 * bw..(yp4 + 1) * bw];
        let l0 = &lum_hmax[ym4 * bw..(ym4 + 1) * bw];
        let l1 = &lum_hmax[ym3 * bw..(ym3 + 1) * bw];
        let l2 = &lum_hmax[ym2 * bw..(ym2 + 1) * bw];
        let l3 = &lum_hmax[ym1 * bw..(ym1 + 1) * bw];
        let l4 = &lum_hmax[by * bw..(by + 1) * bw];
        let l5 = &lum_hmax[yp1 * bw..(yp1 + 1) * bw];
        let l6 = &lum_hmax[yp2 * bw..(yp2 + 1) * bw];
        let l7 = &lum_hmax[yp3 * bw..(yp3 + 1) * bw];
        let l8 = &lum_hmax[yp4 * bw..(yp4 + 1) * bw];
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if bw >= 8 && has_avx2 {
            x_tail = unsafe {
                defringe_shift_row_avx2(
                    m_row,
                    [t0, t1, t2, t3, t4, t5, t6, t7, t8],
                    [l0, l1, l2, l3, l4, l5, l6, l7, l8],
                    &KERNEL,
                    s_row,
                    bw,
                    inv_top,
                    cfg.bright_lo,
                    inv_bright_span,
                    limit,
                    inv_limit,
                    scale_k,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if bw >= 4 {
            x_tail = unsafe {
                defringe_shift_row_neon(
                    m_row,
                    [t0, t1, t2, t3, t4, t5, t6, t7, t8],
                    [l0, l1, l2, l3, l4, l5, l6, l7, l8],
                    &KERNEL,
                    s_row,
                    bw,
                    inv_top,
                    cfg.bright_lo,
                    inv_bright_span,
                    limit,
                    inv_limit,
                    scale_k,
                )
            };
        }
        for x in x_tail..bw {
            let m = m_row[x];
            if m <= 0.0 {
                s_row[x] = 0.0;
                continue;
            }
            let blur_e = t0[x] * KERNEL[0]
                + t1[x] * KERNEL[1]
                + t2[x] * KERNEL[2]
                + t3[x] * KERNEL[3]
                + t4[x] * KERNEL[4]
                + t5[x] * KERNEL[5]
                + t6[x] * KERNEL[6]
                + t7[x] * KERNEL[7]
                + t8[x] * KERNEL[8];
            let mx_lum = l0[x]
                .max(l1[x])
                .max(l2[x])
                .max(l3[x])
                .max(l4[x])
                .max(l5[x])
                .max(l6[x])
                .max(l7[x])
                .max(l8[x]);
            let near_bright = ((mx_lum * inv_top - cfg.bright_lo) * inv_bright_span).clamp(0.0, 1.0);
            let weak = ((2.0 * limit - m) * inv_limit).clamp(0.0, 1.0);
            s_row[x] = scale_k * blur_e * near_bright * weak * m;
        }
    }
    true
}

const DEFRINGE_TILE_W: usize = 256;

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn defringe_apply_u8_row_avx2(out_row: &mut [u8], sh_row: &[f32], luma_shift: f32) -> usize {
    use core::arch::x86_64::*;
    let n = sh_row.len();
    let zero = _mm256_setzero_ps();
    let top = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let ls_v = _mm256_set1_ps(luma_shift);
    let r_mask = _mm256_setr_epi8(
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
    );
    let g_mask = _mm256_setr_epi8(
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
    );
    let b_mask = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let pack_r = _mm256_setr_epi8(
        0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1, -1,
        0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1, -1,
    );
    let pack_g = _mm256_setr_epi8(
        -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1,
        -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1,
    );
    let pack_b = _mm256_setr_epi8(
        -1, -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1,
        -1, -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1,
    );

    let mut x = 0usize;
    unsafe {
        while x + 10 <= n {
            let sh = _mm256_loadu_ps(sh_row.as_ptr().add(x));
            let active = _mm256_cmp_ps::<_CMP_GT_OQ>(sh, zero);
            if _mm256_movemask_ps(active) == 0 {
                x += 8;
                continue;
            }
            let sh_pos = _mm256_and_ps(sh, active);
            let dp = out_row.as_mut_ptr().add(x * 3);
            let v0 = _mm_loadu_si128(dp.cast());
            let v1 = _mm_loadu_si128(dp.add(12).cast());
            let v = _mm256_set_m128i(v1, v0);
            let r = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, r_mask));
            let g = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, g_mask));
            let b = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, b_mask));

            let r_out = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(r, sh_pos), zero), top);
            let g_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(g, _mm256_mul_ps(sh_pos, ls_v)), zero), top);
            let b_out = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(b, sh_pos), zero), top);

            let ri = _mm256_cvttps_epi32(_mm256_add_ps(r_out, half));
            let gi = _mm256_cvttps_epi32(_mm256_add_ps(g_out, half));
            let bi = _mm256_cvttps_epi32(_mm256_add_ps(b_out, half));
            let packed = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(ri, pack_r), _mm256_shuffle_epi8(gi, pack_g)),
                _mm256_shuffle_epi8(bi, pack_b),
            );
            let lo128 = _mm256_castsi256_si128(packed);
            let hi128 = _mm256_extracti128_si256::<1>(packed);
            let comb_lo = _mm_or_si128(lo128, _mm_slli_si128::<12>(hi128));
            let comb_hi = _mm_srli_si128::<4>(hi128);
            _mm_storeu_si128(dp.cast(), comb_lo);
            _mm_storel_epi64(dp.add(16).cast(), comb_hi);
            x += 8;
        }
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn defringe_apply_u8_row_neon(out_row: &mut [u8], sh_row: &[f32], luma_shift: f32) -> usize {
    use core::arch::aarch64::*;
    let n = sh_row.len();
    let zero = vdupq_n_f32(0.0);
    let top = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let ls_v = vdupq_n_f32(luma_shift);
    let mut x = 0usize;
    unsafe {
        while x + 8 <= n {
            let sh0 = vld1q_f32(sh_row.as_ptr().add(x));
            let sh1 = vld1q_f32(sh_row.as_ptr().add(x + 4));
            if vmaxvq_f32(vmaxq_f32(sh0, sh1)) <= 0.0 {
                x += 8;
                continue;
            }
            let s0 = vmaxq_f32(sh0, zero);
            let s1 = vmaxq_f32(sh1, zero);
            let dp = out_row.as_mut_ptr().add(x * 3);
            let px = vld3_u8(dp);
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);

            let r_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
            let r_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
            let g_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
            let b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));

            let ro_lo = vminq_f32(vmaxq_f32(vsubq_f32(r_lo, s0), zero), top);
            let ro_hi = vminq_f32(vmaxq_f32(vsubq_f32(r_hi, s1), zero), top);
            let go_lo = vminq_f32(vmaxq_f32(vfmaq_f32(g_lo, s0, ls_v), zero), top);
            let go_hi = vminq_f32(vmaxq_f32(vfmaq_f32(g_hi, s1, ls_v), zero), top);
            let bo_lo = vminq_f32(vmaxq_f32(vsubq_f32(b_lo, s0), zero), top);
            let bo_hi = vminq_f32(vmaxq_f32(vsubq_f32(b_hi, s1), zero), top);

            let ru = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(ro_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(ro_hi, half))),
            );
            let gu = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(go_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(go_hi, half))),
            );
            let bu = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(bo_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(bo_hi, half))),
            );
            vst3_u8(dp, uint8x8x3_t(vqmovn_u16(ru), vqmovn_u16(gu), vqmovn_u16(bu)));
            x += 8;
        }
    }
    x
}

trait DefringeSample: Copy {
    const MAX_VAL: f32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn lum_row_simd(row_slice: &[Self], lum_row: &mut [f32], m_row: &mut [f32], has_avx2: bool) -> (usize, f32, bool);
    fn apply_shift_row_simd(out_row: &mut [Self], sh_row: &[f32], luma_shift: f32, has_avx2: bool) -> usize;
}

impl DefringeSample for u8 {
    const MAX_VAL: f32 = 255.0;
    #[inline(always)] fn to_f32(self) -> f32 { f32::from(self) }
    #[inline(always)] fn from_f32(v: f32) -> Self { (v + 0.5) as u8 }
    #[inline(always)]
    fn lum_row_simd(row_slice: &[Self], lum_row: &mut [f32], m_row: &mut [f32], has_avx2: bool) -> (usize, f32, bool) {
        let _bw = lum_row.len();
        crate::simd_dispatch!(
            has_avx2;
            avx2 => if _bw >= 10 { unsafe { defringe_u8_lum_avx2(row_slice, lum_row, m_row) } } else { (0, 0.0, false) },
            neon => unsafe { defringe_u8_lum_neon(row_slice, lum_row, m_row) },
            fallback => (0, 0.0, false),
        )
    }
    #[inline(always)]
    fn apply_shift_row_simd(out_row: &mut [Self], sh_row: &[f32], luma_shift: f32, has_avx2: bool) -> usize {
        let _n = sh_row.len();
        crate::simd_dispatch!(
            has_avx2;
            avx2 => if _n >= 10 { unsafe { defringe_apply_u8_row_avx2(out_row, sh_row, luma_shift) } } else { 0 },
            neon => if _n >= 8 { unsafe { defringe_apply_u8_row_neon(out_row, sh_row, luma_shift) } } else { 0 },
            fallback => 0,
        )
    }
}

impl DefringeSample for u16 {
    const MAX_VAL: f32 = 65535.0;
    #[inline(always)] fn to_f32(self) -> f32 { f32::from(self) }
    #[inline(always)] fn from_f32(v: f32) -> Self { (v + 0.5) as u16 }
    #[inline(always)]
    fn lum_row_simd(_: &[Self], _: &mut [f32], _: &mut [f32], _: bool) -> (usize, f32, bool) {
        (0, 0.0, false)
    }
    #[inline(always)]
    fn apply_shift_row_simd(_: &mut [Self], _: &[f32], _: f32, _: bool) -> usize {
        0
    }
}

fn defringe_band_typed<T: DefringeSample>(
    band_out: &mut [T],
    local_src: &[T],
    y0_band: usize,
    y1_band: usize,
    a_base: usize,
    width: usize,
    strength: f32,
    cfg: DefringeConfig,
    sc: &mut DefringeScratch,
) {
    let sub_rows = (y1_band - y0_band).min(DEFRINGE_BAND_ROWS).max(1);
    let pad = 8usize;
    const TILE_W: usize = DEFRINGE_TILE_W;
    let total_rows = local_src.len() / (width * 3);
    let stride = width * 3;
    let bright_thr = cfg.bright_lo * T::MAX_VAL;
    let has_avx2 = crate::has_avx2();
    let mut y0 = y0_band;
    while y0 < y1_band {
        let y1 = (y0 + sub_rows).min(y1_band);
        let a = y0.saturating_sub(pad).max(a_base);
        let b = (y1 + pad).min(a_base + total_rows);
        let bh = b - a;
        let mut x0 = 0usize;
        while x0 < width {
            let x1 = (x0 + TILE_W).min(width);
            let xa = x0.saturating_sub(pad);
            let xb = (x1 + pad).min(width);
            let bw = xb - xa;

            let mut max_lum = 0.0f32;
            let mut has_magenta = false;
            for r_off in 0..bh {
                let row_slice = &local_src[(a - a_base + r_off) * stride + xa * 3..(a - a_base + r_off) * stride + xb * 3];
                let lum_row = &mut sc.lum[r_off * bw..(r_off + 1) * bw];
                let m_row = &mut sc.m_buf[r_off * bw..(r_off + 1) * bw];
                let (i_start, row_max, row_mag) = T::lum_row_simd(row_slice, lum_row, m_row, has_avx2);
                if row_max > max_lum { max_lum = row_max; }
                if row_mag { has_magenta = true; }
                for (k, px) in row_slice[i_start * 3..].as_chunks::<3>().0.iter().enumerate() {
                    let i = i_start + k;
                    let r = px[0].to_f32();
                    let g = px[1].to_f32();
                    let bl = px[2].to_f32();
                    let l = crate::rgb_to_y_bt601(r, g, bl);
                    let m = (r + bl) * 0.5 - g;
                    lum_row[i] = l;
                    m_row[i] = m;
                    if l > max_lum { max_lum = l; }
                    if m > 0.0 { has_magenta = true; }
                }
            }
            if has_magenta && max_lum >= bright_thr
                && process_defringe_band(bw, bh, y0, y1, a, T::MAX_VAL, strength, cfg, sc)
            {
                let x_in_tile = x0 - xa;
                let tile_w = x1 - x0;
                let shifts = &sc.shifts[..(y1 - y0) * bw];
                for local_y in 0..(y1 - y0) {
                    let out_row = &mut band_out[(y0 - y0_band + local_y) * stride + x0 * 3..(y0 - y0_band + local_y) * stride + x1 * 3];
                    let sh_row = &shifts[local_y * bw + x_in_tile..local_y * bw + x_in_tile + tile_w];
                    let done = T::apply_shift_row_simd(out_row, sh_row, cfg.luma_shift, has_avx2);
                    for (px, &sh) in out_row[done * 3..].as_chunks_mut::<3>().0.iter_mut().zip(sh_row[done..].iter()) {
                        if sh > 0.0 {
                            let r = (px[0].to_f32() - sh).clamp(0.0, T::MAX_VAL);
                            let g = (px[1].to_f32() + cfg.luma_shift * sh).clamp(0.0, T::MAX_VAL);
                            let bl = (px[2].to_f32() - sh).clamp(0.0, T::MAX_VAL);
                            px[0] = T::from_f32(r);
                            px[1] = T::from_f32(g);
                            px[2] = T::from_f32(bl);
                        }
                    }
                }
            }
            x0 = x1;
        }
        y0 = y1;
    }
}

/// Fused chroma denoise + purple-fringe suppression in a single L2-tiled pass.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
/// `nr_cfg` and `df_cfg` may be null (uses defaults).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mars_isp_chroma_defringe_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength_nr: usize,
    nr_cfg: *const super::chroma_denoise::ChromaDenoiseConfig,
    strength_df: f32,
    df_cfg: *const DefringeConfig,
    sample_bytes: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || width == 0 || height == 0 || strength_nr == 0 || !strength_df.is_finite() {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let nr_config = if nr_cfg.is_null() {
        super::chroma_denoise::ChromaDenoiseConfig::default()
    } else {
        unsafe { *nr_cfg }.sanitize()
    };
    let df_config = if df_cfg.is_null() {
        DefringeConfig::default()
    } else {
        unsafe { *df_cfg }.sanitize()
    };

    if sample_bytes == 2 && samples <= isize::MAX as usize / size_of::<u16>()
        && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned()
    {
        let s = unsafe { slice::from_raw_parts(src.cast::<u16>(), samples) };
        let d = unsafe { slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
        super::chroma_denoise::denoise_chroma_impl(s, d, width, height, strength_nr, 257.0, 32768.0, 65535.0, nr_config);
        if strength_df > 0.0 {
            let rc = unsafe { mars_isp_defringe_v2(dst, width, height, strength_df, &df_config, 2) };
            return rc;
        }
        return 0;
    }

    if sample_bytes != 1 {
        return -1;
    }

    let (Some(s), Some(d)) = (
        unsafe { crate::ffi_slice(src, samples) },
        unsafe { crate::ffi_slice_mut(dst, samples) },
    ) else {
        return -1;
    };
    fused_chroma_u8(Some(s), d, width, height, strength_nr, nr_config, strength_df, df_config)
}

/// Process a private RGB8 output in place. No concurrent reads from another band's writes.
/// # Safety
/// Supply width*height*3 writable bytes and valid optional configuration pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_chroma_defringe_inplace_v1(
    dst: *mut u8, width: usize, height: usize, strength_nr: usize,
    nr_cfg: *const super::chroma_denoise::ChromaDenoiseConfig,
    strength_df: f32, df_cfg: *const DefringeConfig,
) -> i32 {
    if strength_nr == 0 || !strength_df.is_finite() || strength_df <= 0.0 { return -1; }
    let Some(samples) = crate::checked_samples(width, height, 3) else { return -1 };
    let Some(d) = (unsafe { crate::ffi_slice_mut(dst, samples) }) else { return -1 };
    let nr = unsafe { nr_cfg.as_ref() }.copied().unwrap_or_default().sanitize();
    let df = unsafe { df_cfg.as_ref() }.copied().unwrap_or_default().sanitize();
    fused_chroma_u8(None, d, width, height, strength_nr, nr, strength_df, df)
}

#[allow(clippy::too_many_arguments)]
fn fused_chroma_u8(
    src: Option<&[u8]>, d: &mut [u8], width: usize, height: usize, strength_nr: usize,
    nr_config: super::chroma_denoise::ChromaDenoiseConfig, strength_df: f32, df_config: DefringeConfig,
) -> i32 {
    let pixels = width * height;
    let planes = super::chroma_denoise::compute_chroma_planes(src.unwrap_or(d), width, height, strength_nr, 1.0, 128.0, nr_config);
    if strength_df <= 0.0 {
        let Some(s) = src else { return -1 };
        let stride = width * 3;
        let use_avx2 = crate::has_avx2();
        crate::parallel_rows_mut(d, stride, height, pixels, 131_072, |y_start, dst_chunk| {
            let mut csc = super::chroma_denoise::ChromaRowScratch::new(planes.sw, width);
            for (dy, dst_row) in dst_chunk.chunks_exact_mut(stride).enumerate() {
                let y = y_start + dy;
                super::chroma_denoise::apply_chroma_row(&planes, &s[y * stride..(y + 1) * stride], dst_row, y, width, 255.0, use_avx2, &mut csc);
            }
        });
        return 0;
    }

    let pad = 8usize;
    let stride = width * 3;
    let threads = crate::parallel_threads(height, pixels, 131_072);
    let band_rows = height.div_ceil(threads).clamp(64, 512);
    let band_bytes = band_rows * stride;
    let num_bands = height.div_ceil(band_rows);
    let max_bw = (DEFRINGE_TILE_W + 2 * pad).min(width);
    let sub_h = DEFRINGE_BAND_ROWS;
    let use_avx2 = crate::has_avx2();

    // With no separate source, snapshot only the rows crossing band boundaries.
    // Within each band the rolling overlap already contains every overwritten row.
    let halos: Vec<_> = if src.is_none() {
        (1..num_bands).map(|i| {
            let seam = i * band_rows;
            d[(seam - pad) * stride..(seam + pad).min(height) * stride].to_vec()
        }).collect()
    } else {
        Vec::new()
    };

    let run_band = |b_idx: usize, chunk: &mut [u8]| {
        let y0 = b_idx * band_rows;
        let y1 = (y0 + band_rows).min(height);
        let band_h = y1 - y0;
        let mut band = FUSED_BAND.with(|slot| slot.take())
            .filter(|b| b.width == width && b.sw == planes.sw)
            .unwrap_or_else(|| FusedBand {
                width,
                sw: planes.sw,
                df: DefringeScratch::new(sub_h + 2 * pad, sub_h, max_bw),
                chroma: super::chroma_denoise::ChromaRowScratch::new(planes.sw, width),
                rgb: vec![0u8; (sub_h + 2 * pad) * stride],
            });
        let local_src = &mut band.rgb;
        let mut prev_sub_a = 0usize;
        let mut prev_sub_b = 0usize;

        for sy in (0..band_h).step_by(sub_h) {
            let sy1 = (sy + sub_h).min(band_h);
            let abs_sy0 = y0 + sy;
            let abs_sy1 = y0 + sy1;
            let sub_a = abs_sy0.saturating_sub(pad);
            let sub_b = (abs_sy1 + pad).min(height);
            let needed = sub_b - sub_a;

            let fill_from = if prev_sub_b > sub_a {
                let overlap = prev_sub_b - sub_a;
                let off = (sub_a - prev_sub_a) * stride;
                local_src.copy_within(off..off + overlap * stride, 0);
                sub_a + overlap
            } else {
                sub_a
            };

            for y in fill_from..sub_b {
                let l_off = (y - sub_a) * stride;
                let (input, offset): (&[u8], usize) = if let Some(s) = src {
                    (s, y)
                } else if y < y0 {
                    (&halos[b_idx - 1], y + pad - y0)
                } else if y >= y1 {
                    (&halos[b_idx], y + pad - y1)
                } else {
                    debug_assert!(y >= abs_sy0);
                    (chunk, y - y0)
                };
                super::chroma_denoise::apply_chroma_row(
                    &planes,
                    &input[offset * stride..(offset + 1) * stride],
                    &mut local_src[l_off..l_off + stride],
                    y,
                    width,
                    255.0,
                    use_avx2,
                    &mut band.chroma,
                );
            }
            prev_sub_a = sub_a;
            prev_sub_b = sub_b;

            let top_rows = abs_sy0 - sub_a;
            let cur_rows = abs_sy1 - abs_sy0;
            let sub_chunk = &mut chunk[sy * stride..sy1 * stride];
            sub_chunk.copy_from_slice(&local_src[top_rows * stride..(top_rows + cur_rows) * stride]);
            defringe_band_typed(
                sub_chunk,
                &local_src[..needed * stride],
                abs_sy0,
                abs_sy1,
                sub_a,
                width,
                strength_df,
                df_config,
                &mut band.df,
            );
        }
        if width <= 4096 {
            FUSED_BAND.with(|slot| slot.set(Some(band)));
        }
    };

    if num_bands > 1 && threads > 1 {
        let chunk_slots: Vec<std::sync::Mutex<Option<&mut [u8]>>> = d
            .chunks_mut(band_bytes)
            .map(|c| std::sync::Mutex::new(Some(c)))
            .collect();
        crate::parallel_for(num_bands, threads, |b_idx| {
            let Ok(mut guard) = chunk_slots[b_idx].lock() else { return; };
            let Some(chunk) = guard.take() else { return; };
            run_band(b_idx, chunk);
        });
    } else {
        for (b_idx, chunk) in d.chunks_mut(band_bytes).enumerate() {
            run_band(b_idx, chunk);
        }
    }
    0
}

/// Suppress purple fringe along high-contrast edges in-place with configurable thresholds.
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
/// `cfg` may be null (uses defaults) or point to a valid `DefringeConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_defringe_v2(
    rgb: *mut u8,
    width: usize,
    height: usize,
    strength: f32,
    cfg: *const DefringeConfig,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || !strength.is_finite() || strength < 0.0 {
        return -1;
    }
    if strength == 0.0 || width == 0 || height == 0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let config = if cfg.is_null() {
        DefringeConfig::default()
    } else {
        unsafe { *cfg }.sanitize()
    };

    let threads = crate::parallel_threads(height, pixels, 131_072);
    // One band per participant. Even a single worker reads bounded sub-strips.
    let band_rows = height.div_ceil(threads).max(64);

    #[allow(clippy::too_many_arguments)]
    fn run_defringe<T: Copy + Send + Sync>(
        buf: &mut [T],
        width: usize,
        height: usize,
        band_rows: usize,
        pixels: usize,
        strength: f32,
        cfg: DefringeConfig,
        band_fn: fn(&mut [T], &[T], usize, usize, usize, usize, f32, DefringeConfig, &mut DefringeScratch),
    ) {
        let pad = 8usize;
        let stride = width * 3;
        let band_bytes = band_rows * stride;
        let num_bands = height.div_ceil(band_rows);
        let max_bw = (DEFRINGE_TILE_W + 2 * pad).min(width);
        // Pre-copy only the small boundary halos (2 * pad rows per band) and process in L2-sized sub-strips
        let mut halos: Vec<(Vec<T>, Vec<T>)> = Vec::with_capacity(num_bands);
        for b_idx in 0..num_bands {
            let y0 = b_idx * band_rows;
            let y1 = (y0 + band_rows).min(height);
            let a = y0.saturating_sub(pad);
            let b = (y1 + pad).min(height);
            let top = buf[a * stride..y0 * stride].to_vec();
            let bot = buf[y1 * stride..b * stride].to_vec();
            halos.push((top, bot));
        }
        let chunk_slots: Vec<std::sync::Mutex<Option<&mut [T]>>> = buf
            .chunks_mut(band_bytes)
            .map(|c| std::sync::Mutex::new(Some(c)))
            .collect();
        let sub_h = DEFRINGE_BAND_ROWS;
        let threads = crate::parallel_threads(height, pixels, 131_072);
        crate::parallel_for(num_bands, threads, |b_idx| {
            let Ok(mut guard) = chunk_slots[b_idx].lock() else { return; };
            let Some(chunk) = guard.take() else { return; };
            let (top_halo, bot_halo) = &halos[b_idx];
            let y0 = b_idx * band_rows;
            let y1 = (y0 + band_rows).min(height);
            let band_h = y1 - y0;
            let mut sc = DefringeScratch::new(sub_h + 2 * pad, sub_h, max_bw);
            let mut local_src = Vec::with_capacity((sub_h + 2 * pad) * stride);
            let mut prev_tail = top_halo.clone();
            for sy in (0..band_h).step_by(sub_h) {
                let sy1 = (sy + sub_h).min(band_h);
                let abs_sy0 = y0 + sy;
                let abs_sy1 = y0 + sy1;
                let sub_a = abs_sy0.saturating_sub(pad);
                let sub_b = (abs_sy1 + pad).min(height);
                let top_rows = abs_sy0 - sub_a;
                let bot_rows = sub_b - abs_sy1;

                local_src.clear();
                if top_rows > 0 {
                    let tail_avail = prev_tail.len() / stride;
                    let use_tail = top_rows.min(tail_avail);
                    let tail_start = (tail_avail - use_tail) * stride;
                    local_src.extend_from_slice(&prev_tail[tail_start..]);
                }
                local_src.extend_from_slice(&chunk[sy * stride..sy1 * stride]);
                if bot_rows > 0 {
                    if sy1 < band_h {
                        let avail_in_chunk = (band_h - sy1).min(bot_rows);
                        local_src.extend_from_slice(&chunk[sy1 * stride..(sy1 + avail_in_chunk) * stride]);
                        if avail_in_chunk < bot_rows {
                            let rem = bot_rows - avail_in_chunk;
                            local_src.extend_from_slice(&bot_halo[..rem * stride]);
                        }
                    } else {
                        local_src.extend_from_slice(&bot_halo[..bot_rows * stride]);
                    }
                }

                let sub_chunk = &mut chunk[sy * stride..sy1 * stride];
                // Save unmodified tail of current sub_chunk before in-place modification
                let keep_rows = pad.min(sy1 - sy);
                prev_tail.clear();
                prev_tail.extend_from_slice(&sub_chunk[(sy1 - sy - keep_rows) * stride..]);

                band_fn(sub_chunk, &local_src, abs_sy0, abs_sy1, sub_a, width, strength, cfg, &mut sc);
            }
        });
    }

    match sample_bytes {
        1 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb, samples) }) else { return -1; };
            run_defringe(buf, width, height, band_rows, pixels, strength, config, defringe_band_typed::<u8>);
            0
        }
        2 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<u16>(), samples) }) else { return -1; };
            run_defringe(buf, width, height, band_rows, pixels, strength, config, defringe_band_typed::<u16>);
            0
        }
        _ => -1,
    }
}

/// Suppress purple fringe along high-contrast edges in-place (uint8 or uint16 RGB).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_defringe_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    strength: f32,
    sample_bytes: usize,
) -> i32 {
    unsafe { mars_isp_defringe_v2(rgb, width, height, strength, core::ptr::null(), sample_bytes) }
}

