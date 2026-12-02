//! Post-processing filters: purple-fringe suppression and chroma denoising.
use core::mem::size_of;
use core::slice;

const DEFRINGE_CONTRAST_LO: f32 = 0.12;
const DEFRINGE_CONTRAST_HI: f32 = 0.30;
const DEFRINGE_BRIGHT_LO: f32 = 0.35;
const DEFRINGE_BRIGHT_SPAN: f32 = 0.20;
const DEFRINGE_SOBEL_GAIN: f32 = 4.0;
const DEFRINGE_BAND_ROWS: usize = 256;
const DEFRINGE_LUMA_SHIFT: f32 = 0.704;
const DEFRINGE_MAX_FRAC: f32 = 0.12;

#[inline(always)]
fn clamp_idx(i: isize, len: usize) -> usize {
    if i <= 0 {
        0
    } else if i as usize >= len {
        len - 1
    } else {
        i as usize
    }
}

fn process_defringe_band(
    lum: &[f32],
    m_buf: &[f32],
    bw: usize,
    bh: usize,
    y0: usize,
    y1: usize,
    a: usize,
    top: f32,
    strength: f32,
    out_shifts: &mut [f32],
) -> bool {
    let mut max_lum = 0.0f32;
    let mut has_magenta = false;
    for (&l, &m) in lum.iter().zip(m_buf.iter()) {
        if l > max_lum {
            max_lum = l;
        }
        if m > 0.0 {
            has_magenta = true;
        }
    }
    if !has_magenta || max_lum < DEFRINGE_BRIGHT_LO * top {
        return false;
    }

    let n = bh * bw;
    let mut edge = vec![0.0f32; n];
    let inv_gain = 1.0 / (DEFRINGE_SOBEL_GAIN * top);
    let inv_span = 1.0 / (DEFRINGE_CONTRAST_HI - DEFRINGE_CONTRAST_LO);
    let mut any_edge = false;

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
            let e0 = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
            if e0 > 0.0 {
                any_edge = true;
                e_row[0] = e0.min(1.0);
            }
            for x in 1..bw - 1 {
                let gxx = (rt[x + 1] + 2.0 * rm[x + 1] + rb[x + 1]) - (rt[x - 1] + 2.0 * rm[x - 1] + rb[x - 1]);
                let gyy = (rb[x - 1] + 2.0 * rb[x] + rb[x + 1]) - (rt[x - 1] + 2.0 * rt[x] + rt[x + 1]);
                let e = ((gxx * gxx + gyy * gyy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
                if e > 0.0 {
                    any_edge = true;
                    e_row[x] = e.min(1.0);
                }
            }
            let lx = bw - 1;
            gx = (rt[lx] + 2.0 * rm[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rm[lx - 1] + rb[lx - 1]);
            gy = (rb[lx - 1] + 2.0 * rb[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rt[lx] + rt[lx]);
            let el = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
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
                let e = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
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
    let mut hmax3 = vec![0.0f32; n];
    let mut hmax5 = vec![0.0f32; n];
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
            for x in 2..bw - 2 {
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
    let mut dil = edge;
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
        for x in 0..bw {
            d_row[x] = r_m2[x].max(r_m1[x]).max(r_0[x]).max(r_p1[x]).max(r_p2[x]);
        }
    }

    // Separable Gaussian blur sigma=1.5 (radius 4)
    const KERNEL: [f32; 9] = [
        0.007614, 0.036075, 0.109586, 0.213445, 0.266560, 0.213445, 0.109586, 0.036075, 0.007614,
    ];
    let mut tmp = hmax3;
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
            for x in 4..bw - 4 {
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
    let mut lum_hmax = hmax5;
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
            for x in 4..bw - 4 {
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

    let limit = DEFRINGE_MAX_FRAC * top;
    let inv_limit = 1.0 / limit;
    let inv_bright_span = 1.0 / DEFRINGE_BRIGHT_SPAN;
    let inv_top = 1.0 / top;
    let scale_k = strength / (1.0 + DEFRINGE_LUMA_SHIFT);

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
        for x in 0..bw {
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
            let near_bright = ((mx_lum * inv_top - DEFRINGE_BRIGHT_LO) * inv_bright_span).clamp(0.0, 1.0);
            let weak = ((2.0 * limit - m) * inv_limit).clamp(0.0, 1.0);
            s_row[x] = scale_k * blur_e * near_bright * weak * m;
        }
    }
    true
}

fn defringe_band_u8(band_out: &mut [u8], full_src: &[u8], y0: usize, y1: usize, width: usize, height: usize, strength: f32) {
    let pad = 8usize;
    let a = y0.saturating_sub(pad);
    let b = (y1 + pad).min(height);
    let bh = b - a;
    let n = bh * width;
    let mut lum = vec![0.0f32; n];
    let mut m_buf = vec![0.0f32; n];
    for (i, px) in full_src[a * width * 3..b * width * 3].chunks_exact(3).enumerate() {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let bl = px[2] as f32;
        lum[i] = 0.299 * r + 0.587 * g + 0.114 * bl;
        m_buf[i] = (r + bl) * 0.5 - g;
    }
    let mut shifts = vec![0.0f32; (y1 - y0) * width];
    if !process_defringe_band(&lum, &m_buf, width, bh, y0, y1, a, 255.0, strength, &mut shifts) {
        return;
    }
    for (px, &sh) in band_out.chunks_exact_mut(3).zip(shifts.iter()) {
        if sh > 0.0 {
            let r = (px[0] as f32 - sh).clamp(0.0, 255.0);
            let g = (px[1] as f32 + DEFRINGE_LUMA_SHIFT * sh).clamp(0.0, 255.0);
            let bl = (px[2] as f32 - sh).clamp(0.0, 255.0);
            px[0] = (r + 0.5) as u8;
            px[1] = (g + 0.5) as u8;
            px[2] = (bl + 0.5) as u8;
        }
    }
}

fn defringe_band_u16(band_out: &mut [u16], full_src: &[u16], y0: usize, y1: usize, width: usize, height: usize, strength: f32) {
    let pad = 8usize;
    let a = y0.saturating_sub(pad);
    let b = (y1 + pad).min(height);
    let bh = b - a;
    let n = bh * width;
    let mut lum = vec![0.0f32; n];
    let mut m_buf = vec![0.0f32; n];
    for (i, px) in full_src[a * width * 3..b * width * 3].chunks_exact(3).enumerate() {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let bl = px[2] as f32;
        lum[i] = 0.299 * r + 0.587 * g + 0.114 * bl;
        m_buf[i] = (r + bl) * 0.5 - g;
    }
    let mut shifts = vec![0.0f32; (y1 - y0) * width];
    if !process_defringe_band(&lum, &m_buf, width, bh, y0, y1, a, 65535.0, strength, &mut shifts) {
        return;
    }
    for (px, &sh) in band_out.chunks_exact_mut(3).zip(shifts.iter()) {
        if sh > 0.0 {
            let r = (px[0] as f32 - sh).clamp(0.0, 65535.0);
            let g = (px[1] as f32 + DEFRINGE_LUMA_SHIFT * sh).clamp(0.0, 65535.0);
            let bl = (px[2] as f32 - sh).clamp(0.0, 65535.0);
            px[0] = (r + 0.5) as u16;
            px[1] = (g + 0.5) as u16;
            px[2] = (bl + 0.5) as u16;
        }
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

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(height);
    let band_rows = if pixels >= 131_072 && threads > 1 {
        height.div_ceil(threads).max(64)
    } else {
        DEFRINGE_BAND_ROWS
    };

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            let src_copy = buf.to_vec();
            let stride = width * 3;
            let band_bytes = band_rows * stride;
            let num_bands = height.div_ceil(band_rows);
            if num_bands > 1 && pixels >= 131_072 {
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                        let y0 = b_idx * band_rows;
                        let y1 = (y0 + band_rows).min(height);
                        let src_ref = &src_copy;
                        scope.spawn(move || {
                            defringe_band_u8(chunk, src_ref, y0, y1, width, height, strength);
                        });
                    }
                });
            } else {
                for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                    let y0 = b_idx * band_rows;
                    let y1 = (y0 + band_rows).min(height);
                    defringe_band_u8(chunk, &src_copy, y0, y1, width, height, strength);
                }
            }
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            let src_copy = buf.to_vec();
            let stride = width * 3;
            let band_bytes = band_rows * stride;
            let num_bands = height.div_ceil(band_rows);
            if num_bands > 1 && pixels >= 131_072 {
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                        let y0 = b_idx * band_rows;
                        let y1 = (y0 + band_rows).min(height);
                        let src_ref = &src_copy;
                        scope.spawn(move || {
                            defringe_band_u16(chunk, src_ref, y0, y1, width, height, strength);
                        });
                    }
                });
            } else {
                for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                    let y0 = b_idx * band_rows;
                    let y1 = (y0 + band_rows).min(height);
                    defringe_band_u16(chunk, &src_copy, y0, y1, width, height, strength);
                }
            }
            0
        }
        _ => -1,
    }
}

trait ChromaSample: Copy + Send + Sync {
    fn to_u32(self) -> u32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl ChromaSample for u8 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u8 }
}

impl ChromaSample for u16 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u16 }
}

#[inline(always)]
fn median9_f32(mut v: [f32; 9]) -> f32 {
    for i in 1..9 {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = key;
    }
    v[4]
}

fn median_and_blur_plane(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut med = vec![0.0f32; n];
    for y in 0..h {
        let ym = clamp_idx(y as isize - 1, h);
        let yp = clamp_idx(y as isize + 1, h);
        let r_m = &src[ym * w..(ym + 1) * w];
        let r_0 = &src[y * w..(y + 1) * w];
        let r_p = &src[yp * w..(yp + 1) * w];
        let out_m = &mut med[y * w..(y + 1) * w];
        if w > 2 {
            out_m[0] = median9_f32([
                r_m[0], r_m[0], r_m[1],
                r_0[0], r_0[0], r_0[1],
                r_p[0], r_p[0], r_p[1],
            ]);
            for x in 1..w - 1 {
                out_m[x] = median9_f32([
                    r_m[x - 1], r_m[x], r_m[x + 1],
                    r_0[x - 1], r_0[x], r_0[x + 1],
                    r_p[x - 1], r_p[x], r_p[x + 1],
                ]);
            }
            let lx = w - 1;
            out_m[lx] = median9_f32([
                r_m[lx - 1], r_m[lx], r_m[lx],
                r_0[lx - 1], r_0[lx], r_0[lx],
                r_p[lx - 1], r_p[lx], r_p[lx],
            ]);
        } else {
            for x in 0..w {
                let xm = clamp_idx(x as isize - 1, w);
                let xp = clamp_idx(x as isize + 1, w);
                out_m[x] = median9_f32([
                    r_m[xm], r_m[x], r_m[xp],
                    r_0[xm], r_0[x], r_0[xp],
                    r_p[xm], r_p[x], r_p[xp],
                ]);
            }
        }
    }
    // Separable Gaussian sigma=1.0 (radius 3)
    const GK: [f32; 7] = [0.004433, 0.054006, 0.242036, 0.399050, 0.242036, 0.054006, 0.004433];
    let mut tmp = vec![0.0f32; n];
    for y in 0..h {
        let m_row = &med[y * w..(y + 1) * w];
        let t_row = &mut tmp[y * w..(y + 1) * w];
        if w > 6 {
            for x in 0..3 {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
            for x in 3..w - 3 {
                t_row[x] = m_row[x - 3] * GK[0]
                    + m_row[x - 2] * GK[1]
                    + m_row[x - 1] * GK[2]
                    + m_row[x] * GK[3]
                    + m_row[x + 1] * GK[4]
                    + m_row[x + 2] * GK[5]
                    + m_row[x + 3] * GK[6];
            }
            for x in w - 3..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
        } else {
            for x in 0..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
        }
    }
    let mut out = vec![0.0f32; n];
    for y in 0..h {
        let ym3 = clamp_idx(y as isize - 3, h);
        let ym2 = clamp_idx(y as isize - 2, h);
        let ym1 = clamp_idx(y as isize - 1, h);
        let yp1 = clamp_idx(y as isize + 1, h);
        let yp2 = clamp_idx(y as isize + 2, h);
        let yp3 = clamp_idx(y as isize + 3, h);
        let r_m3 = &tmp[ym3 * w..(ym3 + 1) * w];
        let r_m2 = &tmp[ym2 * w..(ym2 + 1) * w];
        let r_m1 = &tmp[ym1 * w..(ym1 + 1) * w];
        let r_0 = &tmp[y * w..(y + 1) * w];
        let r_p1 = &tmp[yp1 * w..(yp1 + 1) * w];
        let r_p2 = &tmp[yp2 * w..(yp2 + 1) * w];
        let r_p3 = &tmp[yp3 * w..(yp3 + 1) * w];
        let o_row = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            o_row[x] = r_m3[x] * GK[0]
                + r_m2[x] * GK[1]
                + r_m1[x] * GK[2]
                + r_0[x] * GK[3]
                + r_p1[x] * GK[4]
                + r_p2[x] * GK[5]
                + r_p3[x] * GK[6];
        }
    }
    out
}

fn denoise_chroma_impl<T: ChromaSample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    strength: usize,
    k_scale: f32,
    mid: f32,
    top: f32,
    gray_floor: bool,
) {
    let scale = strength.max(1);
    let sw = (width / scale).max(1);
    let sh = (height / scale).max(1);
    let sn = sw * sh;
    let mut sy_buf = vec![0.0f32; sn];
    let mut scr_buf = vec![0.0f32; sn];
    let mut scb_buf = vec![0.0f32; sn];

    let step_y = height as f32 / sh as f32;
    let step_x = width as f32 / sw as f32;
    let mut x_bounds = Vec::with_capacity(sw);
    for ox in 0..sw {
        let x0 = ((ox as f32) * step_x) as usize;
        let x1 = (((ox + 1) as f32) * step_x).ceil() as usize;
        x_bounds.push((x0, x1.clamp(x0 + 1, width)));
    }

    let downsample_chunk = |oy_start: usize, sy_c: &mut [f32], scr_c: &mut [f32], scb_c: &mut [f32]| {
        let rows_in_chunk = sy_c.len() / sw;
        for dy in 0..rows_in_chunk {
            let oy = oy_start + dy;
            let y0 = ((oy as f32) * step_y) as usize;
            let y1 = (((oy + 1) as f32) * step_y).ceil() as usize;
            let y1 = y1.clamp(y0 + 1, height);
            let y_cnt = (y1 - y0) as u32;
            let base = dy * sw;
            for (ox, &(x0, x1)) in x_bounds.iter().enumerate() {
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                for y in y0..y1 {
                    let row = &src[y * width * 3..(y + 1) * width * 3];
                    for px in row[x0 * 3..x1 * 3].chunks_exact(3) {
                        sr += px[0].to_u32();
                        sg += px[1].to_u32();
                        sb += px[2].to_u32();
                    }
                }
                let inv_cnt = 1.0 / (y_cnt * (x1 - x0) as u32) as f32;
                let r = sr as f32 * inv_cnt;
                let g = sg as f32 * inv_cnt;
                let b = sb as f32 * inv_cnt;
                let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                sy_c[base + ox] = y_val;
                scr_c[base + ox] = (r - y_val) * 0.713 + mid;
                scb_c[base + ox] = (b - y_val) * 0.564 + mid;
            }
        }
    };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    if sh >= 64 && width * height >= 131_072 && threads > 1 {
        let ds_threads = threads.min(sh);
        let rows_per = sh.div_ceil(ds_threads);
        std::thread::scope(|scope| {
            for (t_idx, ((sy_c, scr_c), scb_c)) in sy_buf
                .chunks_mut(rows_per * sw)
                .zip(scr_buf.chunks_mut(rows_per * sw))
                .zip(scb_buf.chunks_mut(rows_per * sw))
                .enumerate()
            {
                let oy_start = t_idx * rows_per;
                scope.spawn(move || downsample_chunk(oy_start, sy_c, scr_c, scb_c));
            }
        });
    } else {
        downsample_chunk(0, &mut sy_buf, &mut scr_buf, &mut scb_buf);
    }

    let (mut cr_clean, mut cb_clean) = if sn >= 16_384 && threads > 1 {
        std::thread::scope(|scope| {
            let h_cr = scope.spawn(|| median_and_blur_plane(&scr_buf, sw, sh));
            let cb = median_and_blur_plane(&scb_buf, sw, sh);
            (h_cr.join().unwrap(), cb)
        })
    } else {
        (
            median_and_blur_plane(&scr_buf, sw, sh),
            median_and_blur_plane(&scb_buf, sw, sh),
        )
    };

    if gray_floor {
        let y_lo = 12.0 * k_scale;
        let inv_y_span = 1.0 / (36.0 * k_scale);
        for i in 0..sn {
            let t = ((sy_buf[i] - y_lo) * inv_y_span).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            cr_clean[i] = mid + (cr_clean[i] - mid) * smooth;
            cb_clean[i] = mid + (cb_clean[i] - mid) * smooth;
        }
    }

    let scale_y = sh as f32 / height as f32;
    let scale_x = sw as f32 / width as f32;
    let mut x_sample = Vec::with_capacity(width);
    for x in 0..width {
        let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
        let x0 = fx as usize;
        let x1 = (x0 + 1).min(sw - 1);
        x_sample.push((x0, x1, fx - x0 as f32));
    }

    let row_samples = width * 3;
    let process_rows = |y_start: usize, dst_chunk: &mut [T]| {
        let cr_ref = &cr_clean;
        let cb_ref = &cb_clean;
        let x_map = &x_sample;
        for (dy, dst_row) in dst_chunk.chunks_exact_mut(row_samples).enumerate() {
            let y = y_start + dy;
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let cr_r0 = &cr_ref[y0 * sw..(y0 + 1) * sw];
            let cr_r1 = &cr_ref[y1 * sw..(y1 + 1) * sw];
            let cb_r0 = &cb_ref[y0 * sw..(y0 + 1) * sw];
            let cb_r1 = &cb_ref[y1 * sw..(y1 + 1) * sw];
            let src_row = &src[y * row_samples..(y + 1) * row_samples];
            for ((src_px, dst_px), &(x0, x1, wx)) in src_row
                .chunks_exact(3)
                .zip(dst_row.chunks_exact_mut(3))
                .zip(x_map.iter())
            {
                let r = src_px[0].to_f32();
                let g = src_px[1].to_f32();
                let b = src_px[2].to_f32();
                let y_val = 0.299 * r + 0.587 * g + 0.114 * b;

                let cr_t = cr_r0[x0] + (cr_r0[x1] - cr_r0[x0]) * wx;
                let cr_b = cr_r1[x0] + (cr_r1[x1] - cr_r1[x0]) * wx;
                let cr = (cr_t + (cr_b - cr_t) * wy) - mid;

                let cb_t = cb_r0[x0] + (cb_r0[x1] - cb_r0[x0]) * wx;
                let cb_b = cb_r1[x0] + (cb_r1[x1] - cb_r1[x0]) * wx;
                let cb = (cb_t + (cb_b - cb_t) * wy) - mid;

                dst_px[0] = T::from_f32((y_val + 1.403 * cr).clamp(0.0, top));
                dst_px[1] = T::from_f32((y_val - 0.714 * cr - 0.344 * cb).clamp(0.0, top));
                dst_px[2] = T::from_f32((y_val + 1.773 * cb).clamp(0.0, top));
            }
        }
    };

    if height >= 128 && width * height >= 131_072 && threads > 1 {
        let up_threads = threads.min(height);
        let rows_per = height.div_ceil(up_threads);
        std::thread::scope(|scope| {
            for (t_idx, chunk) in dst.chunks_mut(rows_per * row_samples).enumerate() {
                let y_start = t_idx * rows_per;
                scope.spawn(move || process_rows(y_start, chunk));
            }
        });
        return;
    }
    process_rows(0, dst);
}

/// Denoise chroma (Cr/Cb at reduced resolution) with optional deep-shadow gray floor.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v2(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    gray_floor: i32,
    sample_bytes: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || width == 0 || height == 0 || strength == 0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let gf = gray_floor != 0;
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { slice::from_raw_parts(src, samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst, samples) };
            denoise_chroma_impl(s, d, width, height, strength, 1.0, 128.0, 255.0, gf);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>()
            && src.cast::<u16>().is_aligned()
            && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { slice::from_raw_parts(src.cast::<u16>(), samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            denoise_chroma_impl(s, d, width, height, strength, 257.0, 32768.0, 65535.0, gf);
            0
        }
        _ => -1,
    }
}

/// Denoise chroma (Cr/Cb at reduced resolution) while preserving full luminance sharpness.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    sample_bytes: usize,
) -> i32 {
    unsafe { mars_isp_denoise_chroma_v2(src, dst, width, height, strength, 1, sample_bytes) }
}

/// Apply radial shading gain in-place (hyperbolic falloff/boost matching server_360).
/// Supports `sample_bytes` = 1 (uint8), 2 (uint16), or 4 (float32).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_radial_shade_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    edge: f32,
    start: f32,
    slope: f32,
    ref_r: f32,
    boost: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null()
        || width == 0
        || height == 0
        || !cx.is_finite()
        || !cy.is_finite()
        || !edge.is_finite()
        || !start.is_finite()
        || !slope.is_finite()
        || slope <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let ref_scale = if ref_r > start && boost > 1.0 {
        1.0 + (ref_r - start) / slope
    } else {
        1.0
    };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let row_samples = width * 3;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(height);

    let gain_at = |dx: f32, dy2: f32| -> f32 {
        let d = (dx * dx + dy2).sqrt();
        let over = (d - start).max(0.0);
        let mut g = 1.0 / (1.0 + over * inv_slope);
        if ref_scale > 1.0 {
            g = (g * ref_scale).min(max_gain);
        }
        g.max(edge)
    };

    match sample_bytes {
        4 if samples <= isize::MAX as usize / size_of::<f32>() && rgb.cast::<f32>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<f32>(), samples) };
            let process = |y0: usize, chunk: &mut [f32]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] *= g;
                        px[1] *= g;
                        px[2] *= g;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            let process = |y0: usize, chunk: &mut [u16]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] = (px[0] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                        px[1] = (px[1] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                        px[2] = (px[2] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            let process = |y0: usize, chunk: &mut [u8]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] = (px[0] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                        px[1] = (px[1] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                        px[2] = (px[2] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        _ => -1,
    }
}

/// Zero out pixels outside `rim_mask` or inside `core_mask` around `(cx, cy)`.
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_mask_ring_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    core_mask: f32,
    rim_mask: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || width == 0 || height == 0 || !cx.is_finite() || !cy.is_finite() {
        return -1;
    }
    if core_mask <= 0.0 && rim_mask <= 0.0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let row_samples = width * 3;
    let rim2 = rim_mask * rim_mask;
    let core2 = core_mask * core_mask;

    fn mask_rows<T: Default + Copy>(
        y0: usize,
        chunk: &mut [T],
        width: usize,
        row_samples: usize,
        cx: f32,
        cy: f32,
        core_mask: f32,
        rim_mask: f32,
        core2: f32,
        rim2: f32,
    ) {
        let zero = T::default();
        for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            let ady = dy.abs();
            if rim_mask > 0.0 {
                if ady >= rim_mask {
                    row.fill(zero);
                    continue;
                }
                let half = (rim2 - dy * dy).sqrt();
                let left = ((cx - half).ceil().max(0.0) as usize).min(width);
                let right = (((cx + half) as isize + 1).max(0) as usize).min(width);
                row[..left * 3].fill(zero);
                row[right * 3..].fill(zero);
            }
            if core_mask > 0.0 && ady < core_mask {
                let inner = (core2 - dy * dy).sqrt();
                let c0 = ((cx - inner).floor().max(0.0) as usize).min(width);
                let c1 = (((cx + inner) as isize + 1).max(0) as usize).min(width);
                if c0 < c1 {
                    row[c0 * 3..c1 * 3].fill(zero);
                }
            }
        }
    }

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defringe_skips_dark_frame_and_reduces_magenta_edge() {
        let (w, h) = (16, 16);
        let mut dark = vec![15u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_defringe_v1(dark.as_mut_ptr(), w, h, 0.85, 1), 0);
        }
        assert!(dark.iter().all(|&v| v == 15));

        let mut img = vec![230u8; w * h * 3];
        for x in 0..w {
            let idx = (8 * w + x) * 3;
            img[idx] = 140;
            img[idx + 1] = 80;
            img[idx + 2] = 140;
        }
        let before_rb = img[(8 * w + 8) * 3];
        let before_g = img[(8 * w + 8) * 3 + 1];
        unsafe {
            assert_eq!(mars_isp_defringe_v1(img.as_mut_ptr(), w, h, 0.85, 1), 0);
        }
        assert!(img[(8 * w + 8) * 3] < before_rb);
        assert!(img[(8 * w + 8) * 3 + 1] > before_g);
    }

    #[test]
    fn denoise_chroma_preserves_luma_and_desaturates_deep_shadows() {
        let (w, h) = (16, 16);
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = if i % 2 == 0 { 12 } else { 4 };
            src[i * 3 + 1] = 8;
            src[i * 3 + 2] = if i % 2 == 0 { 4 } else { 12 };
        }
        let mut dst = vec![0u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_denoise_chroma_v1(src.as_ptr(), dst.as_mut_ptr(), w, h, 4, 1), 0);
        }
        // Deep shadows (Y <= 12) should be neutralized toward gray when gray_floor=1
        for px in dst.chunks_exact(3) {
            assert!(px[0].abs_diff(px[2]) <= 1);
        }

        // With gray_floor=0, dark violet/saturated color is preserved
        let mut dark_violet = vec![0u8; w * h * 3];
        for px in dark_violet.chunks_exact_mut(3) {
            px[0] = 18;
            px[1] = 2;
            px[2] = 24;
        }
        let mut dst_uv = vec![0u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_denoise_chroma_v2(dark_violet.as_ptr(), dst_uv.as_mut_ptr(), w, h, 4, 0, 1), 0);
        }
        assert!(dst_uv[2] > dst_uv[1] + 10);
    }

    #[test]
    fn radial_shade_and_mask_ring_work_as_expected() {
        let (w, h) = (16, 16);
        let mut f_img = vec![100.0f32; w * h * 3];
        unsafe {
            assert_eq!(
                mars_isp_radial_shade_v1(f_img.as_mut_ptr().cast::<u8>(), w, h, 8.0, 8.0, 0.3, 2.0, 4.0, 6.0, 3.0, 4),
                0
            );
        }
        // Center pixel (d=0 <= start=2) has gain = 1.0 * (1 + (6-2)/4) = 2.0 -> 200.0
        assert!((f_img[(8 * w + 8) * 3] - 200.0).abs() < 1e-3);

        let mut u_img = vec![200u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_mask_ring_v1(u_img.as_mut_ptr(), w, h, 8.0, 8.0, 2.0, 6.0, 1), 0);
        }
        assert_eq!(&u_img[(8 * w + 8) * 3..(8 * w + 8) * 3 + 3], &[0, 0, 0]);
        assert_eq!(&u_img[0..3], &[0, 0, 0]);
        assert_eq!(&u_img[(8 * w + 12) * 3..(8 * w + 12) * 3 + 3], &[200, 200, 200]);
    }
}
