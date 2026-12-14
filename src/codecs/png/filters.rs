#[inline(always)]
pub(super) fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn filter_row_sub_avx2(row: &[u8], bpp: usize, out: &mut [u8]) -> usize {
    use core::arch::x86_64::*;
    let n = row.len();
    let mut i = bpp;
    while i + 32 <= n {
        let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(i).cast::<__m256i>()) };
        let prev = unsafe { _mm256_loadu_si256(row.as_ptr().add(i - bpp).cast::<__m256i>()) };
        let diff = _mm256_sub_epi8(cur, prev);
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), diff) };
        i += 32;
    }
    i
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn paeth32_avx2(
    cur: core::arch::x86_64::__m256i,
    left: core::arch::x86_64::__m256i,
    up: core::arch::x86_64::__m256i,
    upleft: core::arch::x86_64::__m256i,
    maskff: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let paeth16 = |c128: __m128i, a128: __m128i, b128: __m128i, ul128: __m128i| -> __m256i {
        let c16 = _mm256_cvtepu8_epi16(c128);
        let a16 = _mm256_cvtepu8_epi16(a128);
        let b16 = _mm256_cvtepu8_epi16(b128);
        let ul16 = _mm256_cvtepu8_epi16(ul128);
        let pa = _mm256_abs_epi16(_mm256_sub_epi16(b16, ul16));
        let pb = _mm256_abs_epi16(_mm256_sub_epi16(a16, ul16));
        let pc = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_add_epi16(a16, b16), _mm256_add_epi16(ul16, ul16)));
        let min_ab = _mm256_min_epi16(pa, pb);
        let min_all = _mm256_min_epi16(min_ab, pc);
        let ma = _mm256_cmpeq_epi16(pa, min_all);
        let mb = _mm256_cmpeq_epi16(pb, min_all);
        let pred = _mm256_blendv_epi8(ul16, b16, mb);
        let pred = _mm256_blendv_epi8(pred, a16, ma);
        _mm256_and_si256(_mm256_sub_epi16(c16, pred), maskff)
    };
    let lo = paeth16(
        _mm256_castsi256_si128(cur),
        _mm256_castsi256_si128(left),
        _mm256_castsi256_si128(up),
        _mm256_castsi256_si128(upleft),
    );
    let hi = paeth16(
        _mm256_extracti128_si256::<1>(cur),
        _mm256_extracti128_si256::<1>(left),
        _mm256_extracti128_si256::<1>(up),
        _mm256_extracti128_si256::<1>(upleft),
    );
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(lo, hi))
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn filter_row_adaptive_avx2(row: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8]) -> u8 {
    use core::arch::x86_64::*;
    let n = row.len();
    let zero = _mm256_setzero_si256();
    let mask7f = _mm256_set1_epi8(0x7F);
    let maskff = _mm256_set1_epi16(0x00FF);

    #[inline(always)]
    unsafe fn hsum_sad(v: __m256i) -> u64 {
        let mut a = [0u64; 4];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast::<__m256i>(), v) };
        a[0] + a[1] + a[2] + a[3]
    }

    // Score None (0) & Sub (1)
    let mut v_none = zero;
    let mut v_sub = zero;
    let mut s_none = 0u64;
    let mut s_sub = 0u64;
    for i in 0..bpp.min(n) {
        let v = (row[i] as i8 as i32).unsigned_abs() as u64;
        s_none += v;
        s_sub += v;
    }
    let mut i = bpp;
    while i + 32 <= n {
        let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(i).cast::<__m256i>()) };
        let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(i - bpp).cast::<__m256i>()) };
        v_none = _mm256_add_epi64(v_none, _mm256_sad_epu8(_mm256_abs_epi8(cur), zero));
        v_sub = _mm256_add_epi64(v_sub, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, left)), zero));
        i += 32;
    }
    s_none += unsafe { hsum_sad(v_none) };
    s_sub += unsafe { hsum_sad(v_sub) };
    for j in i..n {
        s_none += (row[j] as i8 as i32).unsigned_abs() as u64;
        s_sub += (row[j].wrapping_sub(row[j - bpp]) as i8 as i32).unsigned_abs() as u64;
    }

    let mut best_type = 0u8;
    let mut best_score = s_none;
    if s_sub < best_score {
        best_score = s_sub;
        best_type = 1;
    }

    if let Some(pr) = prev {
        // Score Up (2), Avg (3), Paeth (4)
        let mut v_up = zero;
        let mut v_avg = zero;
        let mut v_paeth = zero;
        let mut s_up = 0u64;
        let mut s_avg = 0u64;
        let mut s_paeth = 0u64;
        for j in 0..bpp.min(n) {
            let u = (row[j].wrapping_sub(pr[j]) as i8 as i32).unsigned_abs() as u64;
            s_up += u;
            s_paeth += u;
            let avg = pr[j] >> 1;
            s_avg += (row[j].wrapping_sub(avg) as i8 as i32).unsigned_abs() as u64;
        }
        let mut k = bpp;
        while k + 32 <= n {
            let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(k).cast::<__m256i>()) };
            let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(k - bpp).cast::<__m256i>()) };
            let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(k).cast::<__m256i>()) };
            let upleft = unsafe { _mm256_loadu_si256(pr.as_ptr().add(k - bpp).cast::<__m256i>()) };

            // Up
            v_up = _mm256_add_epi64(v_up, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, up)), zero));

            // Avg: floor((left + up) / 2) = (left & up) + ((left ^ up) >> 1)
            let xor_lu = _mm256_xor_si256(left, up);
            let shr = _mm256_and_si256(_mm256_srli_epi16(xor_lu, 1), mask7f);
            let avg = _mm256_add_epi8(_mm256_and_si256(left, up), shr);
            v_avg = _mm256_add_epi64(v_avg, _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(cur, avg)), zero));

            let p_diff = unsafe { paeth32_avx2(cur, left, up, upleft, maskff) };
            v_paeth = _mm256_add_epi64(v_paeth, _mm256_sad_epu8(_mm256_abs_epi8(p_diff), zero));
            k += 32;
        }
        s_up += unsafe { hsum_sad(v_up) };
        s_avg += unsafe { hsum_sad(v_avg) };
        s_paeth += unsafe { hsum_sad(v_paeth) };
        for j in k..n {
            s_up += (row[j].wrapping_sub(pr[j]) as i8 as i32).unsigned_abs() as u64;
            let avg = ((u16::from(row[j - bpp]) + u16::from(pr[j])) >> 1) as u8;
            s_avg += (row[j].wrapping_sub(avg) as i8 as i32).unsigned_abs() as u64;
            let p = paeth_predictor(row[j - bpp], pr[j], pr[j - bpp]);
            s_paeth += (row[j].wrapping_sub(p) as i8 as i32).unsigned_abs() as u64;
        }
        if s_up < best_score {
            best_score = s_up;
            best_type = 2;
        }
        if s_avg < best_score {
            best_score = s_avg;
            best_type = 3;
        }
        if s_paeth < best_score {
            best_type = 4;
        }
    }

    // Write winning filter once
    match best_type {
        0 => dst.copy_from_slice(row),
        1 => {
            dst[..bpp.min(n)].copy_from_slice(&row[..bpp.min(n)]);
            let start = unsafe { filter_row_sub_avx2(row, bpp, dst) };
            for j in start..n {
                dst[j] = row[j].wrapping_sub(row[j - bpp]);
            }
        }
        2 => {
            let pr = prev.unwrap();
            let mut j = 0usize;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), _mm256_sub_epi8(cur, up)) };
                j += 32;
            }
            for x in j..n {
                dst[x] = row[x].wrapping_sub(pr[x]);
            }
        }
        3 => {
            let pr = prev.unwrap();
            for j in 0..bpp.min(n) {
                dst[j] = row[j].wrapping_sub(pr[j] >> 1);
            }
            let mut j = bpp;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                let xor_lu = _mm256_xor_si256(left, up);
                let shr = _mm256_and_si256(_mm256_srli_epi16(xor_lu, 1), mask7f);
                let avg = _mm256_add_epi8(_mm256_and_si256(left, up), shr);
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), _mm256_sub_epi8(cur, avg)) };
                j += 32;
            }
            for x in j..n {
                let avg = ((u16::from(row[x - bpp]) + u16::from(pr[x])) >> 1) as u8;
                dst[x] = row[x].wrapping_sub(avg);
            }
        }
        _ => {
            let pr = prev.unwrap();
            for j in 0..bpp.min(n) {
                dst[j] = row[j].wrapping_sub(pr[j]);
            }
            let mut j = bpp;
            while j + 32 <= n {
                let cur = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let left = unsafe { _mm256_loadu_si256(row.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let up = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j).cast::<__m256i>()) };
                let upleft = unsafe { _mm256_loadu_si256(pr.as_ptr().add(j - bpp).cast::<__m256i>()) };
                let p_diff = unsafe { paeth32_avx2(cur, left, up, upleft, maskff) };
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(j).cast::<__m256i>(), p_diff) };
                j += 32;
            }
            for x in j..n {
                let p = paeth_predictor(row[x - bpp], pr[x], pr[x - bpp]);
                dst[x] = row[x].wrapping_sub(p);
            }
        }
    }
    best_type
}

pub(super) fn filter_row_adaptive_u8_ret(row: &[u8], prev: Option<&[u8]>, bpp: usize, dst: &mut [u8], _cand: &mut [u8]) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if crate::has_avx2() && row.len() >= 64 {
        return unsafe { filter_row_adaptive_avx2(row, prev, bpp, dst) };
    }
    let cand = _cand;
    let n = row.len();
    let mut best_type = 0u8;
    let mut best_score: u64 = row.iter().map(|&b| (b as i8 as i32).unsigned_abs() as u64).sum();
    dst.copy_from_slice(row);

    {
        let mut score = 0u64;
        for i in 0..bpp.min(n) {
            let v = row[i];
            cand[i] = v;
            score += (v as i8 as i32).unsigned_abs() as u64;
        }
        for i in bpp..n {
            let v = row[i].wrapping_sub(row[i - bpp]);
            cand[i] = v;
            score += (v as i8 as i32).unsigned_abs() as u64;
        }
        if score < best_score {
            best_score = score;
            best_type = 1;
            dst.copy_from_slice(cand);
        }
    }

    if let Some(pr) = prev {
        {
            let mut score = 0u64;
            for i in 0..n {
                let v = row[i].wrapping_sub(pr[i]);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_score = score;
                best_type = 2;
                dst.copy_from_slice(cand);
            }
        }
        {
            let mut score = 0u64;
            for i in 0..bpp.min(n) {
                let avg = pr[i] >> 1;
                let v = row[i].wrapping_sub(avg);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            for i in bpp..n {
                let avg = ((u16::from(row[i - bpp]) + u16::from(pr[i])) >> 1) as u8;
                let v = row[i].wrapping_sub(avg);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_score = score;
                best_type = 3;
                dst.copy_from_slice(cand);
            }
        }
        {
            let mut score = 0u64;
            for i in 0..bpp.min(n) {
                let v = row[i].wrapping_sub(pr[i]);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            for i in bpp..n {
                let p = paeth_predictor(row[i - bpp], pr[i], pr[i - bpp]);
                let v = row[i].wrapping_sub(p);
                cand[i] = v;
                score += (v as i8 as i32).unsigned_abs() as u64;
            }
            if score < best_score {
                best_type = 4;
                dst.copy_from_slice(cand);
            }
        }
    }
    best_type
}

pub(super) fn filter_rows_none_gray_u16(src: &[u16], raw_scanlines: &mut [u8], width: usize, height: usize) {
    let src_stride = width;
    let dst_stride = 1 + width * 2;
    crate::parallel_zip_rows(src, raw_scanlines, src_stride, dst_stride, height, width * height, 65_536, |_, sc, dc| {
        for (sr, dr) in sc.chunks_exact(src_stride).zip(dc.chunks_exact_mut(dst_stride)) {
            dr[0] = 0; // None filter
            let out = &mut dr[1..];
            for (x, &v) in sr.iter().enumerate() {
                let be = v.to_be_bytes();
                out[x * 2] = be[0];
                out[x * 2 + 1] = be[1];
            }
        }
    });
}
