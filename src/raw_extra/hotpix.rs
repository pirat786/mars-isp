use core::{mem::size_of, slice};
use super::{Median8Sample, cfa_subplanes_process, median8};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hotpix_row_u16_avx2(
    rm: &[u16],
    r0: &[u16],
    rp: &[u16],
    out_row: &mut [u16],
    thr: u16,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn cmp_swap_vec(a: &mut __m256i, b: &mut __m256i) {
        unsafe {
            let lo = _mm256_min_epu16(*a, *b);
            let hi = _mm256_max_epu16(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inner_end = r0.len().saturating_sub(1);
    let mut x = 1usize;
    let thr_vec = _mm256_set1_epi16(thr as i16);
    let zero = _mm256_setzero_si256();

    while x + 16 <= inner_end {
        unsafe {
            let mut v0 = _mm256_loadu_si256(rm.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v1 = _mm256_loadu_si256(rm.as_ptr().add(x).cast::<__m256i>());
            let mut v2 = _mm256_loadu_si256(rm.as_ptr().add(x + 1).cast::<__m256i>());
            let mut v3 = _mm256_loadu_si256(r0.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v4 = _mm256_loadu_si256(r0.as_ptr().add(x + 1).cast::<__m256i>());
            let mut v5 = _mm256_loadu_si256(rp.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v6 = _mm256_loadu_si256(rp.as_ptr().add(x).cast::<__m256i>());
            let mut v7 = _mm256_loadu_si256(rp.as_ptr().add(x + 1).cast::<__m256i>());

            cmp_swap_vec(&mut v0, &mut v1);
            cmp_swap_vec(&mut v2, &mut v3);
            cmp_swap_vec(&mut v4, &mut v5);
            cmp_swap_vec(&mut v6, &mut v7);

            cmp_swap_vec(&mut v0, &mut v2);
            cmp_swap_vec(&mut v1, &mut v3);
            cmp_swap_vec(&mut v4, &mut v6);
            cmp_swap_vec(&mut v5, &mut v7);

            cmp_swap_vec(&mut v1, &mut v2);
            cmp_swap_vec(&mut v5, &mut v6);

            cmp_swap_vec(&mut v0, &mut v4);
            cmp_swap_vec(&mut v1, &mut v5);
            cmp_swap_vec(&mut v2, &mut v6);
            cmp_swap_vec(&mut v3, &mut v7);

            cmp_swap_vec(&mut v2, &mut v4);
            cmp_swap_vec(&mut v3, &mut v5);

            cmp_swap_vec(&mut v3, &mut v4);

            let m = _mm256_avg_epu16(v3, v4);
            let c = _mm256_loadu_si256(r0.as_ptr().add(x).cast::<__m256i>());
            let diff = _mm256_or_si256(_mm256_subs_epu16(c, m), _mm256_subs_epu16(m, c));
            let over = _mm256_subs_epu16(diff, thr_vec);
            let keep_mask = _mm256_cmpeq_epi16(over, zero);
            let res = _mm256_blendv_epi8(m, c, keep_mask);
            _mm256_storeu_si256(out_row.as_mut_ptr().add(x).cast::<__m256i>(), res);
        }
        x += 16;
    }
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hotpix_row_u8_avx2(
    rm: &[u8],
    r0: &[u8],
    rp: &[u8],
    out_row: &mut [u8],
    thr: u8,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn cmp_swap_vec(a: &mut __m256i, b: &mut __m256i) {
        unsafe {
            let lo = _mm256_min_epu8(*a, *b);
            let hi = _mm256_max_epu8(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inner_end = r0.len().saturating_sub(1);
    let mut x = 1usize;
    let thr_vec = _mm256_set1_epi8(thr as i8);
    let zero = _mm256_setzero_si256();

    while x + 32 <= inner_end {
        unsafe {
            let mut v0 = _mm256_loadu_si256(rm.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v1 = _mm256_loadu_si256(rm.as_ptr().add(x).cast::<__m256i>());
            let mut v2 = _mm256_loadu_si256(rm.as_ptr().add(x + 1).cast::<__m256i>());
            let mut v3 = _mm256_loadu_si256(r0.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v4 = _mm256_loadu_si256(r0.as_ptr().add(x + 1).cast::<__m256i>());
            let mut v5 = _mm256_loadu_si256(rp.as_ptr().add(x - 1).cast::<__m256i>());
            let mut v6 = _mm256_loadu_si256(rp.as_ptr().add(x).cast::<__m256i>());
            let mut v7 = _mm256_loadu_si256(rp.as_ptr().add(x + 1).cast::<__m256i>());

            cmp_swap_vec(&mut v0, &mut v1);
            cmp_swap_vec(&mut v2, &mut v3);
            cmp_swap_vec(&mut v4, &mut v5);
            cmp_swap_vec(&mut v6, &mut v7);

            cmp_swap_vec(&mut v0, &mut v2);
            cmp_swap_vec(&mut v1, &mut v3);
            cmp_swap_vec(&mut v4, &mut v6);
            cmp_swap_vec(&mut v5, &mut v7);

            cmp_swap_vec(&mut v1, &mut v2);
            cmp_swap_vec(&mut v5, &mut v6);

            cmp_swap_vec(&mut v0, &mut v4);
            cmp_swap_vec(&mut v1, &mut v5);
            cmp_swap_vec(&mut v2, &mut v6);
            cmp_swap_vec(&mut v3, &mut v7);

            cmp_swap_vec(&mut v2, &mut v4);
            cmp_swap_vec(&mut v3, &mut v5);

            cmp_swap_vec(&mut v3, &mut v4);

            let m = _mm256_avg_epu8(v3, v4);
            let c = _mm256_loadu_si256(r0.as_ptr().add(x).cast::<__m256i>());
            let diff = _mm256_or_si256(_mm256_subs_epu8(c, m), _mm256_subs_epu8(m, c));
            let over = _mm256_subs_epu8(diff, thr_vec);
            let keep_mask = _mm256_cmpeq_epi8(over, zero);
            let res = _mm256_blendv_epi8(m, c, keep_mask);
            _mm256_storeu_si256(out_row.as_mut_ptr().add(x).cast::<__m256i>(), res);
        }
        x += 32;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn hotpix_row_u16_neon(
    rm: &[u16],
    r0: &[u16],
    rp: &[u16],
    out_row: &mut [u16],
    thr: u16,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn cmp_swap_vec(a: &mut uint16x8_t, b: &mut uint16x8_t) {
        unsafe {
            let lo = vminq_u16(*a, *b);
            let hi = vmaxq_u16(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inner_end = r0.len().saturating_sub(1);
    let mut x = 1usize;
    let thr_vec = unsafe { vdupq_n_u16(thr) };

    while x + 8 <= inner_end {
        unsafe {
            let mut v0 = vld1q_u16(rm.as_ptr().add(x - 1));
            let mut v1 = vld1q_u16(rm.as_ptr().add(x));
            let mut v2 = vld1q_u16(rm.as_ptr().add(x + 1));
            let mut v3 = vld1q_u16(r0.as_ptr().add(x - 1));
            let mut v4 = vld1q_u16(r0.as_ptr().add(x + 1));
            let mut v5 = vld1q_u16(rp.as_ptr().add(x - 1));
            let mut v6 = vld1q_u16(rp.as_ptr().add(x));
            let mut v7 = vld1q_u16(rp.as_ptr().add(x + 1));

            cmp_swap_vec(&mut v0, &mut v1);
            cmp_swap_vec(&mut v2, &mut v3);
            cmp_swap_vec(&mut v4, &mut v5);
            cmp_swap_vec(&mut v6, &mut v7);
            cmp_swap_vec(&mut v0, &mut v2);
            cmp_swap_vec(&mut v1, &mut v3);
            cmp_swap_vec(&mut v4, &mut v6);
            cmp_swap_vec(&mut v5, &mut v7);
            cmp_swap_vec(&mut v1, &mut v2);
            cmp_swap_vec(&mut v5, &mut v6);
            cmp_swap_vec(&mut v0, &mut v4);
            cmp_swap_vec(&mut v1, &mut v5);
            cmp_swap_vec(&mut v2, &mut v6);
            cmp_swap_vec(&mut v3, &mut v7);
            cmp_swap_vec(&mut v2, &mut v4);
            cmp_swap_vec(&mut v3, &mut v5);
            cmp_swap_vec(&mut v3, &mut v4);

            let m = vrhaddq_u16(v3, v4);
            let c = vld1q_u16(r0.as_ptr().add(x));
            let diff = vabdq_u16(c, m);
            let mask = vcgtq_u16(diff, thr_vec);
            let res = vbslq_u16(mask, m, c);
            vst1q_u16(out_row.as_mut_ptr().add(x), res);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn hotpix_row_u8_neon(
    rm: &[u8],
    r0: &[u8],
    rp: &[u8],
    out_row: &mut [u8],
    thr: u8,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn cmp_swap_vec(a: &mut uint8x16_t, b: &mut uint8x16_t) {
        unsafe {
            let lo = vminq_u8(*a, *b);
            let hi = vmaxq_u8(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inner_end = r0.len().saturating_sub(1);
    let mut x = 1usize;
    let thr_vec = unsafe { vdupq_n_u8(thr) };

    while x + 16 <= inner_end {
        unsafe {
            let mut v0 = vld1q_u8(rm.as_ptr().add(x - 1));
            let mut v1 = vld1q_u8(rm.as_ptr().add(x));
            let mut v2 = vld1q_u8(rm.as_ptr().add(x + 1));
            let mut v3 = vld1q_u8(r0.as_ptr().add(x - 1));
            let mut v4 = vld1q_u8(r0.as_ptr().add(x + 1));
            let mut v5 = vld1q_u8(rp.as_ptr().add(x - 1));
            let mut v6 = vld1q_u8(rp.as_ptr().add(x));
            let mut v7 = vld1q_u8(rp.as_ptr().add(x + 1));

            cmp_swap_vec(&mut v0, &mut v1);
            cmp_swap_vec(&mut v2, &mut v3);
            cmp_swap_vec(&mut v4, &mut v5);
            cmp_swap_vec(&mut v6, &mut v7);
            cmp_swap_vec(&mut v0, &mut v2);
            cmp_swap_vec(&mut v1, &mut v3);
            cmp_swap_vec(&mut v4, &mut v6);
            cmp_swap_vec(&mut v5, &mut v7);
            cmp_swap_vec(&mut v1, &mut v2);
            cmp_swap_vec(&mut v5, &mut v6);
            cmp_swap_vec(&mut v0, &mut v4);
            cmp_swap_vec(&mut v1, &mut v5);
            cmp_swap_vec(&mut v2, &mut v6);
            cmp_swap_vec(&mut v3, &mut v7);
            cmp_swap_vec(&mut v2, &mut v4);
            cmp_swap_vec(&mut v3, &mut v5);
            cmp_swap_vec(&mut v3, &mut v4);

            let m = vrhaddq_u8(v3, v4);
            let c = vld1q_u8(r0.as_ptr().add(x));
            let diff = vabdq_u8(c, m);
            let mask = vcgtq_u8(diff, thr_vec);
            let res = vbslq_u8(mask, m, c);
            vst1q_u8(out_row.as_mut_ptr().add(x), res);
        }
        x += 16;
    }
    x
}

trait HotpixSample: Median8Sample {
    fn threshold(sigma: f32, mad: f32) -> Option<Self>;
    fn simd_row(rm: &[Self], r0: &[Self], rp: &[Self], out_row: &mut [Self], thr: Self, use_avx2: bool) -> usize;
}

impl HotpixSample for u16 {
    #[inline(always)]
    fn threshold(sigma: f32, mad: f32) -> Option<Self> {
        Some((sigma * mad).max(4.0).floor().clamp(1.0, 65534.0) as u16)
    }
    #[inline(always)]
    fn simd_row(rm: &[Self], r0: &[Self], rp: &[Self], out_row: &mut [Self], thr: Self, use_avx2: bool) -> usize {
        let _ = (rm, r0, rp, &*out_row, thr, use_avx2);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            return unsafe { hotpix_row_u16_avx2(rm, r0, rp, out_row, thr) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { hotpix_row_u16_neon(rm, r0, rp, out_row, thr) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        1
    }
}

impl HotpixSample for u8 {
    #[inline(always)]
    fn threshold(sigma: f32, mad: f32) -> Option<Self> {
        let thr_f = (sigma * mad).max(4.0).floor();
        if thr_f >= 255.0 {
            None
        } else {
            Some(thr_f.max(1.0) as u8)
        }
    }
    #[inline(always)]
    fn simd_row(rm: &[Self], r0: &[Self], rp: &[Self], out_row: &mut [Self], thr: Self, use_avx2: bool) -> usize {
        let _ = (rm, r0, rp, &*out_row, thr, use_avx2);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            return unsafe { hotpix_row_u8_avx2(rm, r0, rp, out_row, thr) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { hotpix_row_u8_neon(rm, r0, rp, out_row, thr) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        1
    }
}

fn hotpix_subplane<T: HotpixSample>(plane: &[T], sw: usize, sh: usize, sigma: f32, use_avx2: bool) -> Vec<T> {
    let mut out = plane.to_vec();
    if sw < 3 || sh < 3 {
        return out;
    }
    let mut sample_diffs = Vec::with_capacity((sh / 7 + 1) * (sw / 7 + 1));
    for y in (1..sh - 1).step_by(7) {
        let rm = &plane[(y - 1) * sw..y * sw];
        let r0 = &plane[y * sw..(y + 1) * sw];
        let rp = &plane[(y + 1) * sw..(y + 2) * sw];
        for x in (1..sw - 1).step_by(7) {
            let m = median8([
                rm[x - 1], rm[x], rm[x + 1],
                r0[x - 1],        r0[x + 1],
                rp[x - 1], rp[x], rp[x + 1],
            ]);
            sample_diffs.push(r0[x].abs_diff(m));
        }
    }
    if sample_diffs.is_empty() {
        return out;
    }
    let mid = sample_diffs.len() / 2;
    let (_, nth, _) = sample_diffs.select_nth_unstable(mid);
    let mad = (nth.to_f32() * 1.4826).max(1.0);
    let Some(thr) = T::threshold(sigma, mad) else {
        return out;
    };

    for y in 1..sh - 1 {
        let rm = &plane[(y - 1) * sw..y * sw];
        let r0 = &plane[y * sw..(y + 1) * sw];
        let rp = &plane[(y + 1) * sw..(y + 2) * sw];
        let out_row = &mut out[y * sw..(y + 1) * sw];
        let mut x = T::simd_row(rm, r0, rp, out_row, thr, use_avx2);
        while x < sw - 1 {
            let c = r0[x];
            let m = median8([
                rm[x - 1], rm[x], rm[x + 1],
                r0[x - 1],        r0[x + 1],
                rp[x - 1], rp[x], rp[x + 1],
            ]);
            if c.abs_diff(m) > thr {
                out_row[x] = m;
            }
            x += 1;
        }
    }
    out
}

fn hotpix_cfa_impl<T: HotpixSample + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    sigma: f32,
    use_avx2: bool,
) {
    cfa_subplanes_process(
        buf,
        width,
        height,
        |v| v,
        |sub, sw, sh| hotpix_subplane(sub, sw, sh, sigma, use_avx2),
        |v| v,
    );
}

/// Filter isolated hot/cold pixels on Bayer CFA per sub-plane using 8-neighbor median + MAD.
///
/// # Safety
/// `raw` must be valid, writable and aligned for `width * height` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_hotpix_cfa_v1(
    raw: *mut u8,
    width: usize,
    height: usize,
    sigma: f32,
    sample_bytes: usize,
) -> i32 {
    if raw.is_null() || width < 6 || height < 6 || !sigma.is_finite() || sigma <= 0.0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    match sample_bytes {
        1 if pixels <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(raw, pixels) };
            hotpix_cfa_impl(buf, width, height, sigma, use_avx2);
            0
        }
        2 if pixels <= isize::MAX as usize / size_of::<u16>() && raw.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(raw.cast::<u16>(), pixels) };
            hotpix_cfa_impl(buf, width, height, sigma, use_avx2);
            0
        }
        _ => -1,
    }
}

