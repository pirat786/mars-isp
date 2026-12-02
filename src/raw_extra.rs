//! Additional RAW/ISP filters: CFA hot-pixel MAD filter, Bayer Anscombe denoiser,
//! luma despeckle+sharpen, and 2D per-channel LSC mesh.
use core::mem::size_of;
use core::slice;

#[inline(always)]
fn median8_u16(mut v: [u16; 8]) -> u16 {
    #[inline(always)]
    fn cmp_swap(v: &mut [u16; 8], a: usize, b: usize) {
        let va = v[a];
        let vb = v[b];
        v[a] = va.min(vb);
        v[b] = va.max(vb);
    }
    cmp_swap(&mut v, 0, 1);
    cmp_swap(&mut v, 2, 3);
    cmp_swap(&mut v, 4, 5);
    cmp_swap(&mut v, 6, 7);

    cmp_swap(&mut v, 0, 2);
    cmp_swap(&mut v, 1, 3);
    cmp_swap(&mut v, 4, 6);
    cmp_swap(&mut v, 5, 7);

    cmp_swap(&mut v, 1, 2);
    cmp_swap(&mut v, 5, 6);

    cmp_swap(&mut v, 0, 4);
    cmp_swap(&mut v, 1, 5);
    cmp_swap(&mut v, 2, 6);
    cmp_swap(&mut v, 3, 7);

    cmp_swap(&mut v, 2, 4);
    cmp_swap(&mut v, 3, 5);

    cmp_swap(&mut v, 3, 4);
    ((u32::from(v[3]) + u32::from(v[4]) + 1) >> 1) as u16
}

#[inline(always)]
fn median8_u8(mut v: [u8; 8]) -> u8 {
    #[inline(always)]
    fn cmp_swap(v: &mut [u8; 8], a: usize, b: usize) {
        let va = v[a];
        let vb = v[b];
        v[a] = va.min(vb);
        v[b] = va.max(vb);
    }
    cmp_swap(&mut v, 0, 1);
    cmp_swap(&mut v, 2, 3);
    cmp_swap(&mut v, 4, 5);
    cmp_swap(&mut v, 6, 7);

    cmp_swap(&mut v, 0, 2);
    cmp_swap(&mut v, 1, 3);
    cmp_swap(&mut v, 4, 6);
    cmp_swap(&mut v, 5, 7);

    cmp_swap(&mut v, 1, 2);
    cmp_swap(&mut v, 5, 6);

    cmp_swap(&mut v, 0, 4);
    cmp_swap(&mut v, 1, 5);
    cmp_swap(&mut v, 2, 6);
    cmp_swap(&mut v, 3, 7);

    cmp_swap(&mut v, 2, 4);
    cmp_swap(&mut v, 3, 5);

    cmp_swap(&mut v, 3, 4);
    ((u16::from(v[3]) + u16::from(v[4]) + 1) >> 1) as u8
}

#[inline(always)]
fn median9_f32(mut v: [f32; 9]) -> f32 {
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

fn hotpix_subplane_u16(plane: &[u16], sw: usize, sh: usize, sigma: f32, use_avx2: bool) -> Vec<u16> {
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
            let m = median8_u16([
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
    let mad = (f32::from(*nth) * 1.4826).max(1.0);
    let thr = (sigma * mad).max(4.0).floor().clamp(1.0, 65534.0) as u16;

    for y in 1..sh - 1 {
        let rm = &plane[(y - 1) * sw..y * sw];
        let r0 = &plane[y * sw..(y + 1) * sw];
        let rp = &plane[(y + 1) * sw..(y + 2) * sw];
        let out_row = &mut out[y * sw..(y + 1) * sw];

        #[allow(unused_mut, unused_assignments)]
        let mut x = 1usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            x = unsafe { hotpix_row_u16_avx2(rm, r0, rp, out_row, thr) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;
        #[cfg(target_arch = "aarch64")]
        {
            x = unsafe { hotpix_row_u16_neon(rm, r0, rp, out_row, thr) };
        }

        while x < sw - 1 {
            let c = r0[x];
            let m = median8_u16([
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

fn hotpix_subplane_u8(plane: &[u8], sw: usize, sh: usize, sigma: f32, use_avx2: bool) -> Vec<u8> {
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
            let m = median8_u8([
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
    let mad = (f32::from(*nth) * 1.4826).max(1.0);
    let thr_f = (sigma * mad).max(4.0).floor();
    if thr_f >= 255.0 {
        return out;
    }
    let thr = thr_f.max(1.0) as u8;

    for y in 1..sh - 1 {
        let rm = &plane[(y - 1) * sw..y * sw];
        let r0 = &plane[y * sw..(y + 1) * sw];
        let rp = &plane[(y + 1) * sw..(y + 2) * sw];
        let out_row = &mut out[y * sw..(y + 1) * sw];

        #[allow(unused_mut, unused_assignments)]
        let mut x = 1usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            x = unsafe { hotpix_row_u8_avx2(rm, r0, rp, out_row, thr) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;
        #[cfg(target_arch = "aarch64")]
        {
            x = unsafe { hotpix_row_u8_neon(rm, r0, rp, out_row, thr) };
        }

        while x < sw - 1 {
            let c = r0[x];
            let m = median8_u8([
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

fn hotpix_cfa_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    sigma: f32,
    use_avx2: bool,
    filter_sub: fn(&[T], usize, usize, f32, bool) -> Vec<T>,
) {
    let process_phase = |oy: usize, ox: usize| -> (usize, usize, Vec<T>) {
        let sh = (height - oy).div_ceil(2);
        let sw = (width - ox).div_ceil(2);
        let mut sub = Vec::with_capacity(sw * sh);
        for sy in 0..sh {
            let row = &buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                sub.push(row[ox + sx * 2]);
            }
        }
        (sw, sh, filter_sub(&sub, sw, sh, sigma, use_avx2))
    };

    let results = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| process_phase(0, 0));
        let h1 = scope.spawn(|| process_phase(0, 1));
        let h2 = scope.spawn(|| process_phase(1, 0));
        let r3 = process_phase(1, 1);
        [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap(), r3]
    });

    for ((oy, ox), (sw, sh, clean)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().zip(results) {
        for sy in 0..sh {
            let row = &mut buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                row[ox + sx * 2] = clean[sy * sw + sx];
            }
        }
    }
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
            hotpix_cfa_impl(buf, width, height, sigma, use_avx2, hotpix_subplane_u8);
            0
        }
        2 if pixels <= isize::MAX as usize / size_of::<u16>() && raw.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(raw.cast::<u16>(), pixels) };
            hotpix_cfa_impl(buf, width, height, sigma, use_avx2, hotpix_subplane_u16);
            0
        }
        _ => -1,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn denoise_anscombe_row_avx2(
    ans: &[f32],
    o_row: &mut [f32],
    y: usize,
    sw: usize,
    inv_2h2: f32,
    white_level: f32,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn fast_exp_neg(x: __m256) -> __m256 {
        unsafe {
            let log2e = _mm256_set1_ps(1.44269504);
            let max_z = _mm256_set1_ps(80.0);
            let z = _mm256_min_ps(_mm256_mul_ps(x, log2e), max_z);
            let n_f = _mm256_floor_ps(z);
            let f = _mm256_sub_ps(z, n_f);
            let c0 = _mm256_set1_ps(1.0);
            let c1 = _mm256_set1_ps(-0.6931472);
            let c2 = _mm256_set1_ps(0.2402265);
            let c3 = _mm256_set1_ps(-0.0555041);
            let poly = _mm256_add_ps(c0, _mm256_mul_ps(f, _mm256_add_ps(c1, _mm256_mul_ps(f, _mm256_add_ps(c2, _mm256_mul_ps(f, c3))))));
            let n_i = _mm256_cvtps_epi32(n_f);
            let pow2_neg_n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), n_i), 23));
            _mm256_mul_ps(poly, pow2_neg_n)
        }
    }

    let inv2h2_v = _mm256_set1_ps(inv_2h2);
    let eps = _mm256_set1_ps(1e-6);
    let qtr = _mm256_set1_ps(0.25);
    let c375 = _mm256_set1_ps(0.375);
    let zero = _mm256_setzero_ps();
    let wlvl = _mm256_set1_ps(white_level);

    let mut x = 2usize;
    while x + 8 <= sw - 2 {
        unsafe {
            let c = _mm256_loadu_ps(ans.as_ptr().add(y * sw + x));
            let mut sum = zero;
            let mut wsum = zero;
            for yy in y - 2..=y + 2 {
                let row_ptr = ans.as_ptr().add(yy * sw + x);
                for dx in -2isize..=2 {
                    let nb = _mm256_loadu_ps(row_ptr.offset(dx));
                    let d = _mm256_sub_ps(nb, c);
                    let w = fast_exp_neg(_mm256_mul_ps(_mm256_mul_ps(d, d), inv2h2_v));
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(nb, w));
                    wsum = _mm256_add_ps(wsum, w);
                }
            }
            let a = _mm256_div_ps(sum, _mm256_max_ps(wsum, eps));
            let lin = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_mul_ps(qtr, _mm256_mul_ps(a, a)), c375), zero), wlvl);
            _mm256_storeu_ps(o_row.as_mut_ptr().add(x), lin);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn denoise_anscombe_row_neon(
    ans: &[f32],
    o_row: &mut [f32],
    y: usize,
    sw: usize,
    inv_2h2: f32,
    white_level: f32,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn fast_exp_neg(x: float32x4_t) -> float32x4_t {
        unsafe {
            let log2e = vdupq_n_f32(1.44269504);
            let max_z = vdupq_n_f32(80.0);
            let z = vminq_f32(vmulq_f32(x, log2e), max_z);
            let n_f = vrndmq_f32(z);
            let f = vsubq_f32(z, n_f);
            let c0 = vdupq_n_f32(1.0);
            let c1 = vdupq_n_f32(-0.6931472);
            let c2 = vdupq_n_f32(0.2402265);
            let c3 = vdupq_n_f32(-0.0555041);
            let poly = vaddq_f32(c0, vmulq_f32(f, vaddq_f32(c1, vmulq_f32(f, vaddq_f32(c2, vmulq_f32(f, c3))))));
            let n_i = vcvtq_s32_f32(n_f);
            let pow2_neg_n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vsubq_s32(vdupq_n_s32(127), n_i)));
            vmulq_f32(poly, pow2_neg_n)
        }
    }

    let inv2h2_v = unsafe { vdupq_n_f32(inv_2h2) };
    let eps = unsafe { vdupq_n_f32(1e-6) };
    let qtr = unsafe { vdupq_n_f32(0.25) };
    let c375 = unsafe { vdupq_n_f32(0.375) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let wlvl = unsafe { vdupq_n_f32(white_level) };

    let mut x = 2usize;
    while x + 4 <= sw - 2 {
        unsafe {
            let c = vld1q_f32(ans.as_ptr().add(y * sw + x));
            let mut sum = zero;
            let mut wsum = zero;
            for yy in y - 2..=y + 2 {
                let row_ptr = ans.as_ptr().add(yy * sw + x);
                for dx in -2isize..=2 {
                    let nb = vld1q_f32(row_ptr.offset(dx));
                    let d = vsubq_f32(nb, c);
                    let w = fast_exp_neg(vmulq_f32(vmulq_f32(d, d), inv2h2_v));
                    sum = vaddq_f32(sum, vmulq_f32(nb, w));
                    wsum = vaddq_f32(wsum, w);
                }
            }
            let a = vdivq_f32(sum, vmaxq_f32(wsum, eps));
            let lin = vminq_f32(vmaxq_f32(vsubq_f32(vmulq_f32(qtr, vmulq_f32(a, a)), c375), zero), wlvl);
            vst1q_f32(o_row.as_mut_ptr().add(x), lin);
        }
        x += 4;
    }
    x
}

fn denoise_anscombe_subplane(plane: &[f32], sw: usize, sh: usize, strength: f32, white_level: f32) -> Vec<f32> {
    let n = sw * sh;
    let mut ans = Vec::with_capacity(n);
    for &v in plane {
        ans.push(2.0 * (v.max(0.0) + 0.375).sqrt());
    }
    // Fast 5x5 range-weighted bilateral filter in Anscombe domain (sigma_range ~ strength)
    let h = (0.85 * strength).max(0.25);
    let inv_2h2 = 0.5 / (h * h);
    let mut out = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _use_avx2 = false;

    for y in 0..sh {
        let o_row = &mut out[y * sw..(y + 1) * sw];
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(sh - 1);
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && y >= 2 && y + 2 < sh && sw >= 12 {
            for x in 0..2 {
                let c = ans[y * sw + x];
                let (mut sum, mut wsum) = (0.0f32, 0.0f32);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(sw - 1);
                for yy in y0..=y1 {
                    let row = &ans[yy * sw..(yy + 1) * sw];
                    for xx in x0..=x1 {
                        let d = row[xx] - c;
                        let w = (-d * d * inv_2h2).exp();
                        sum += row[xx] * w;
                        wsum += w;
                    }
                }
                let a = sum / wsum.max(1e-6);
                o_row[x] = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            }
            x_tail = unsafe { denoise_anscombe_row_avx2(&ans, o_row, y, sw, inv_2h2, white_level) };
        }
        #[cfg(target_arch = "aarch64")]
        if y >= 2 && y + 2 < sh && sw >= 8 {
            for x in 0..2 {
                let c = ans[y * sw + x];
                let (mut sum, mut wsum) = (0.0f32, 0.0f32);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(sw - 1);
                for yy in y0..=y1 {
                    let row = &ans[yy * sw..(yy + 1) * sw];
                    for xx in x0..=x1 {
                        let d = row[xx] - c;
                        let w = (-d * d * inv_2h2).exp();
                        sum += row[xx] * w;
                        wsum += w;
                    }
                }
                let a = sum / wsum.max(1e-6);
                o_row[x] = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            }
            x_tail = unsafe { denoise_anscombe_row_neon(&ans, o_row, y, sw, inv_2h2, white_level) };
        }
        for x in x_tail..sw {
            let c = ans[y * sw + x];
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(sw - 1);
            for yy in y0..=y1 {
                let row = &ans[yy * sw..(yy + 1) * sw];
                for xx in x0..=x1 {
                    let d = row[xx] - c;
                    let w = (-d * d * inv_2h2).exp();
                    sum += row[xx] * w;
                    wsum += w;
                }
            }
            let a = sum / wsum.max(1e-6);
            let lin = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            o_row[x] = lin;
        }
    }
    out
}

fn denoise_bayer_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    strength: f32,
    white_level: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let process_phase = |oy: usize, ox: usize| -> (usize, usize, Vec<f32>) {
        let sh = (height - oy).div_ceil(2);
        let sw = (width - ox).div_ceil(2);
        let mut sub = Vec::with_capacity(sw * sh);
        for sy in 0..sh {
            let row = &buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                sub.push(to_f32(row[ox + sx * 2]));
            }
        }
        (sw, sh, denoise_anscombe_subplane(&sub, sw, sh, strength, white_level))
    };

    let results = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| process_phase(0, 0));
        let h1 = scope.spawn(|| process_phase(0, 1));
        let h2 = scope.spawn(|| process_phase(1, 0));
        let r3 = process_phase(1, 1);
        [h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap(), r3]
    });

    for ((oy, ox), (sw, sh, clean)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().zip(results) {
        for sy in 0..sh {
            let row = &mut buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                row[ox + sx * 2] = from_f32(clean[sy * sw + sx]);
            }
        }
    }
}

/// Variance-stabilized (Anscombe) Bayer CFA denoising per sub-plane before demosaic.
///
/// # Safety
/// `raw` must be valid, writable and aligned for `width * height` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_bayer_v1(
    raw: *mut u8,
    width: usize,
    height: usize,
    strength: f32,
    white_level: f32,
    sample_bytes: usize,
) -> i32 {
    if raw.is_null()
        || width < 4
        || height < 4
        || !strength.is_finite()
        || strength <= 0.0
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    match sample_bytes {
        1 if pixels <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(raw, pixels) };
            denoise_bayer_impl(buf, width, height, strength, white_level, |v| v as f32, |v| (v + 0.5).clamp(0.0, 255.0) as u8);
            0
        }
        2 if pixels <= isize::MAX as usize / size_of::<u16>() && raw.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(raw.cast::<u16>(), pixels) };
            denoise_bayer_impl(buf, width, height, strength, white_level, |v| v as f32, |v| (v + 0.5).clamp(0.0, 65535.0) as u16);
            0
        }
        _ => -1,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sharpen_y_delta_row_avx2(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    delta_row: &mut [f32],
    width: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn cs(a: &mut __m256, b: &mut __m256) {
        unsafe {
            let lo = _mm256_min_ps(*a, *b);
            let hi = _mm256_max_ps(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let inv9 = _mm256_set1_ps(1.0 / 9.0);
    let amt_v = _mm256_set1_ps(amount);
    let thr_v = _mm256_set1_ps(spike_thresh);
    let zero = _mm256_setzero_ps();
    let top_v = _mm256_set1_ps(top);
    let do_spike = spike_thresh > 0.0;

    let mut x = 1usize;
    while x + 8 <= width - 1 {
        unsafe {
            let n0 = _mm256_loadu_ps(rm.as_ptr().add(x - 1));
            let n1 = _mm256_loadu_ps(rm.as_ptr().add(x));
            let n2 = _mm256_loadu_ps(rm.as_ptr().add(x + 1));
            let n3 = _mm256_loadu_ps(r0.as_ptr().add(x - 1));
            let n4 = _mm256_loadu_ps(r0.as_ptr().add(x));
            let n5 = _mm256_loadu_ps(r0.as_ptr().add(x + 1));
            let n6 = _mm256_loadu_ps(rp.as_ptr().add(x - 1));
            let n7 = _mm256_loadu_ps(rp.as_ptr().add(x));
            let n8 = _mm256_loadu_ps(rp.as_ptr().add(x + 1));

            let s = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(n0, n1), _mm256_add_ps(n2, n3)),
                _mm256_add_ps(_mm256_add_ps(n4, n5), _mm256_add_ps(n6, _mm256_add_ps(n7, n8))),
            );
            let blur = _mm256_mul_ps(s, inv9);

            let y_clean = if do_spike {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8) =
                    (n0, n1, n2, n3, n4, n5, n6, n7, n8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
                cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
                cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
                cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
                cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
                let diff = _mm256_and_ps(_mm256_sub_ps(n4, v4), abs_mask);
                let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(diff, thr_v);
                _mm256_blendv_ps(n4, v4, mask)
            } else {
                n4
            };

            let y_new = _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(y_clean, _mm256_mul_ps(amt_v, _mm256_sub_ps(y_clean, blur))), zero),
                top_v,
            );
            _mm256_storeu_ps(delta_row.as_mut_ptr().add(x), _mm256_sub_ps(y_new, n4));
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn sharpen_y_delta_row_neon(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    delta_row: &mut [f32],
    width: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn cs(a: &mut float32x4_t, b: &mut float32x4_t) {
        unsafe {
            let lo = vminq_f32(*a, *b);
            let hi = vmaxq_f32(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inv9 = unsafe { vdupq_n_f32(1.0 / 9.0) };
    let amt_v = unsafe { vdupq_n_f32(amount) };
    let thr_v = unsafe { vdupq_n_f32(spike_thresh) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let top_v = unsafe { vdupq_n_f32(top) };
    let do_spike = spike_thresh > 0.0;

    let mut x = 1usize;
    while x + 4 <= width - 1 {
        unsafe {
            let n0 = vld1q_f32(rm.as_ptr().add(x - 1));
            let n1 = vld1q_f32(rm.as_ptr().add(x));
            let n2 = vld1q_f32(rm.as_ptr().add(x + 1));
            let n3 = vld1q_f32(r0.as_ptr().add(x - 1));
            let n4 = vld1q_f32(r0.as_ptr().add(x));
            let n5 = vld1q_f32(r0.as_ptr().add(x + 1));
            let n6 = vld1q_f32(rp.as_ptr().add(x - 1));
            let n7 = vld1q_f32(rp.as_ptr().add(x));
            let n8 = vld1q_f32(rp.as_ptr().add(x + 1));

            let s = vaddq_f32(
                vaddq_f32(vaddq_f32(n0, n1), vaddq_f32(n2, n3)),
                vaddq_f32(vaddq_f32(n4, n5), vaddq_f32(n6, vaddq_f32(n7, n8))),
            );
            let blur = vmulq_f32(s, inv9);

            let y_clean = if do_spike {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8) =
                    (n0, n1, n2, n3, n4, n5, n6, n7, n8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
                cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
                cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
                cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
                cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
                let diff = vabdq_f32(n4, v4);
                let mask = vcgtq_f32(diff, thr_v);
                vbslq_f32(mask, v4, n4)
            } else {
                n4
            };

            let y_new = vminq_f32(vmaxq_f32(vaddq_f32(y_clean, vmulq_f32(amt_v, vsubq_f32(y_clean, blur))), zero), top_v);
            vst1q_f32(delta_row.as_mut_ptr().add(x), vsubq_f32(y_new, n4));
        }
        x += 4;
    }
    x
}

fn sharpen_y_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let n = width * height;
    let mut y_plane = vec![0.0f32; n];
    let row_samples = width * 3;
    if height >= 128 && n >= 131_072 {
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8).min(height);
        if threads > 1 {
            let rows_per = height.div_ceil(threads);
            std::thread::scope(|scope| {
                for (yc, bc) in y_plane.chunks_mut(rows_per * width).zip(buf.chunks(rows_per * row_samples)) {
                    scope.spawn(move || {
                        for (i, px) in bc.chunks_exact(3).enumerate() {
                            yc[i] = 0.299 * to_f32(px[0]) + 0.587 * to_f32(px[1]) + 0.114 * to_f32(px[2]);
                        }
                    });
                }
            });
        } else {
            for (i, px) in buf.chunks_exact(3).enumerate() {
                y_plane[i] = 0.299 * to_f32(px[0]) + 0.587 * to_f32(px[1]) + 0.114 * to_f32(px[2]);
            }
        }
    } else {
        for (i, px) in buf.chunks_exact(3).enumerate() {
            y_plane[i] = 0.299 * to_f32(px[0]) + 0.587 * to_f32(px[1]) + 0.114 * to_f32(px[2]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _use_avx2 = false;

    let process = |y0: usize, chunk: &mut [T]| {
        let rows = chunk.len() / row_samples;
        let mut delta_row = vec![0.0f32; width];
        for dy in 0..rows {
            let y = y0 + dy;
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            let rm = &y_plane[ym * width..(ym + 1) * width];
            let r0 = &y_plane[y * width..(y + 1) * width];
            let rp = &y_plane[yp * width..(yp + 1) * width];
            let out_row = &mut chunk[dy * row_samples..(dy + 1) * row_samples];

            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && width >= 10 {
                {
                    let x = 0usize;
                    let xm = 0usize;
                    let xp = 1.min(width - 1);
                    let yc = r0[x];
                    let nbs = [rm[xm], rm[x], rm[xp], r0[xm], yc, r0[xp], rp[xm], rp[x], rp[xp]];
                    let mut y_clean = yc;
                    if spike_thresh > 0.0 {
                        let med = median9_f32(nbs);
                        if (yc - med).abs() > spike_thresh { y_clean = med; }
                    }
                    let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                    delta_row[x] = (y_clean + amount * (y_clean - blur)).clamp(0.0, top) - yc;
                }
                x_tail = unsafe { sharpen_y_delta_row_avx2(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 6 {
                {
                    let x = 0usize;
                    let xm = 0usize;
                    let xp = 1.min(width - 1);
                    let yc = r0[x];
                    let nbs = [rm[xm], rm[x], rm[xp], r0[xm], yc, r0[xp], rp[xm], rp[x], rp[xp]];
                    let mut y_clean = yc;
                    if spike_thresh > 0.0 {
                        let med = median9_f32(nbs);
                        if (yc - med).abs() > spike_thresh { y_clean = med; }
                    }
                    let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                    delta_row[x] = (y_clean + amount * (y_clean - blur)).clamp(0.0, top) - yc;
                }
                x_tail = unsafe { sharpen_y_delta_row_neon(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) };
            }

            for x in x_tail..width {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(width - 1);
                let yc = r0[x];
                let nbs = [
                    rm[xm], rm[x], rm[xp],
                    r0[xm], yc,    r0[xp],
                    rp[xm], rp[x], rp[xp],
                ];
                let mut y_clean = yc;
                if spike_thresh > 0.0 {
                    let med = median9_f32(nbs);
                    if (yc - med).abs() > spike_thresh {
                        y_clean = med;
                    }
                }
                let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                let y_new = (y_clean + amount * (y_clean - blur)).clamp(0.0, top);
                delta_row[x] = y_new - yc;
            }
            for x in 0..width {
                let delta = delta_row[x];
                let o = x * 3;
                out_row[o] = from_f32((to_f32(out_row[o]) + delta).clamp(0.0, top));
                out_row[o + 1] = from_f32((to_f32(out_row[o + 1]) + delta).clamp(0.0, top));
                out_row[o + 2] = from_f32((to_f32(out_row[o + 2]) + delta).clamp(0.0, top));
            }
        }
    };

    if height >= 128 && n >= 131_072 {
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8).min(height);
        if threads > 1 {
            let rows_per = height.div_ceil(threads);
            std::thread::scope(|scope| {
                for (ti, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                    let y0 = ti * rows_per;
                    scope.spawn(move || process(y0, chunk));
                }
            });
            return;
        }
    }
    process(0, buf);
}

/// Despeckle single-pixel luma spikes and sharpen luminance in-place (RGB uint8/uint16).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_sharpen_y_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    amount: f32,
    spike_thresh: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || width == 0 || height == 0 || !amount.is_finite() || !spike_thresh.is_finite() {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            sharpen_y_impl(buf, width, height, amount, spike_thresh, 255.0, |v| v as f32, |v| (v + 0.5) as u8);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            sharpen_y_impl(buf, width, height, amount, spike_thresh * 257.0, 65535.0, |v| v as f32, |v| (v + 0.5) as u16);
            0
        }
        _ => -1,
    }
}

fn lsc_mesh_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    mesh: &[f32],
    mesh_w: usize,
    mesh_h: usize,
    channels: usize,
    top_val: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let sx = (mesh_w - 1) as f32 / (width - 1).max(1) as f32;
    let sy = (mesh_h - 1) as f32 / (height - 1).max(1) as f32;
    let max_mx = (mesh_w - 1) as f32;
    let max_my = (mesh_h - 1) as f32;

    let mut x_tab = Vec::with_capacity(width);
    for x in 0..width {
        let fx = (x as f32 * sx).clamp(0.0, max_mx);
        let x0 = fx as usize;
        let x1 = (x0 + 1).min(mesh_w - 1);
        x_tab.push((x0, x1, fx - x0 as f32));
    }
    let elem_per_px = if channels == 3 { 3 } else { 1 };
    let row_elems = width * elem_per_px;

    let process = |y0_row: usize, chunk: &mut [T]| {
        let rows = chunk.len() / row_elems;
        for dy in 0..rows {
            let y = y0_row + dy;
            let fy = (y as f32 * sy).clamp(0.0, max_my);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(mesh_h - 1);
            let wy = fy - y0 as f32;
            let r0_base = y0 * mesh_w;
            let r1_base = y1 * mesh_w;
            let row_slice = &mut chunk[dy * row_elems..(dy + 1) * row_elems];
            if channels == 4 {
                let y_odd = (y & 1) * 2;
                for (x, &(x0, x1, wx)) in x_tab.iter().enumerate() {
                    let ch = y_odd + (x & 1);
                    let g00 = mesh[(r0_base + x0) * 4 + ch];
                    let g01 = mesh[(r0_base + x1) * 4 + ch];
                    let g10 = mesh[(r1_base + x0) * 4 + ch];
                    let g11 = mesh[(r1_base + x1) * 4 + ch];
                    let top = g00 + (g01 - g00) * wx;
                    let bot = g10 + (g11 - g10) * wx;
                    let gain = top + (bot - top) * wy;
                    row_slice[x] = from_f32((to_f32(row_slice[x]) * gain + 0.5).clamp(0.0, top_val));
                }
            } else {
                for (x, &(x0, x1, wx)) in x_tab.iter().enumerate() {
                    let i00 = (r0_base + x0) * 3;
                    let i01 = (r0_base + x1) * 3;
                    let i10 = (r1_base + x0) * 3;
                    let i11 = (r1_base + x1) * 3;
                    let o = x * 3;
                    for ch in 0..3 {
                        let g00 = mesh[i00 + ch];
                        let g01 = mesh[i01 + ch];
                        let g10 = mesh[i10 + ch];
                        let g11 = mesh[i11 + ch];
                        let top = g00 + (g01 - g00) * wx;
                        let bot = g10 + (g11 - g10) * wx;
                        let gain = top + (bot - top) * wy;
                        row_slice[o + ch] = from_f32((to_f32(row_slice[o + ch]) * gain + 0.5).clamp(0.0, top_val));
                    }
                }
            }
        }
    };

    if height >= 128 && width * height >= 131_072 {
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8).min(height);
        if threads > 1 {
            let rows_per = height.div_ceil(threads);
            std::thread::scope(|scope| {
                for (ti, chunk) in buf.chunks_mut(rows_per * row_elems).enumerate() {
                    let y0 = ti * rows_per;
                    scope.spawn(move || process(y0, chunk));
                }
            });
            return;
        }
    }
    process(0, buf);
}

/// Apply 2D per-channel LSC gain mesh in-place (4 channels for Bayer 2D, 3 channels for RGB).
/// `mesh` layout: `[mesh_h, mesh_w, channels]` float32 gains.
///
/// # Safety
/// `buf` and `mesh` must be valid and aligned for their respective sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_lsc_mesh_v1(
    buf: *mut u8,
    width: usize,
    height: usize,
    mesh: *const f32,
    mesh_w: usize,
    mesh_h: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if buf.is_null() || mesh.is_null() || width == 0 || height == 0 || mesh_w < 2 || mesh_h < 2 {
        return -1;
    }
    if channels != 3 && channels != 4 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let elem_per_px = if channels == 3 { 3 } else { 1 };
    let Some(samples) = pixels.checked_mul(elem_per_px) else {
        return -1;
    };
    let mesh_slice = unsafe { slice::from_raw_parts(mesh, mesh_w * mesh_h * channels) };

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { slice::from_raw_parts_mut(buf, samples) };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 255.0, |v| v as f32, |v| v as u8);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && buf.cast::<u16>().is_aligned() => {
            let s = unsafe { slice::from_raw_parts_mut(buf.cast::<u16>(), samples) };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 65535.0, |v| v as f32, |v| v as u16);
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotpix_cfa_fixes_single_outlier_and_keeps_uniform() {
        let (w, h) = (80, 16);
        let mut bayer = vec![100u16; w * h];
        bayer[6 * w + 6] = 900;
        bayer[6 * w + 24] = 2;
        unsafe {
            assert_eq!(mars_isp_hotpix_cfa_v1(bayer.as_mut_ptr().cast::<u8>(), w, h, 6.0, 2), 0);
        }
        assert_eq!(bayer[6 * w + 6], 100);
        assert_eq!(bayer[6 * w + 24], 100);
        assert_eq!(bayer[0], 100);

        let mut bayer8 = vec![100u8; w * h];
        bayer8[6 * w + 10] = 240;
        bayer8[6 * w + 42] = 5;
        unsafe {
            assert_eq!(mars_isp_hotpix_cfa_v1(bayer8.as_mut_ptr(), w, h, 6.0, 1), 0);
        }
        assert_eq!(bayer8[6 * w + 10], 100);
        assert_eq!(bayer8[6 * w + 42], 100);
        assert_eq!(bayer8[0], 100);
    }

    #[test]
    fn denoise_bayer_and_sharpen_y_and_lsc_mesh() {
        let (w, h) = (16, 16);
        let mut bayer = vec![400u16; w * h];
        bayer[4 * w + 4] = 430;
        unsafe {
            assert_eq!(mars_isp_denoise_bayer_v1(bayer.as_mut_ptr().cast::<u8>(), w, h, 1.0, 1023.0, 2), 0);
        }
        assert!(bayer[4 * w + 4] < 430);

        let mut rgb = vec![100u8; w * h * 3];
        rgb[(8 * w + 8) * 3] = 200;
        rgb[(8 * w + 8) * 3 + 1] = 200;
        rgb[(8 * w + 8) * 3 + 2] = 200;
        unsafe {
            assert_eq!(mars_isp_sharpen_y_v1(rgb.as_mut_ptr(), w, h, 0.25, 10.0, 1), 0);
        }
        assert!(rgb[(8 * w + 8) * 3] < 200);

        let mut bayer8 = vec![100u8; w * h];
        let mesh = vec![2.0f32; 2 * 2 * 4];
        unsafe {
            assert_eq!(mars_isp_lsc_mesh_v1(bayer8.as_mut_ptr(), w, h, mesh.as_ptr(), 2, 2, 4, 1), 0);
        }
        assert_eq!(bayer8[0], 200);
    }
}
