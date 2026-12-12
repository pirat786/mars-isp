use super::Sample;

#[inline(always)]
fn malvar_pixel<T: Sample>(
    r_m2: &[T],
    r_m1: &[T],
    r_0: &[T],
    r_p1: &[T],
    r_p2: &[T],
    xm2: usize,
    xm1: usize,
    x0: usize,
    xp1: usize,
    xp2: usize,
    color: usize,
    red_row: bool,
    max_val: i32,
) -> [T; 3] {
    let c = r_0[x0].to_u32() as i32;
    let l = r_0[xm1].to_u32() as i32;
    let r = r_0[xp1].to_u32() as i32;
    let u = r_m1[x0].to_u32() as i32;
    let d = r_p1[x0].to_u32() as i32;
    let ll = r_0[xm2].to_u32() as i32;
    let rr = r_0[xp2].to_u32() as i32;
    let uu = r_m2[x0].to_u32() as i32;
    let dd = r_p2[x0].to_u32() as i32;
    let ul = r_m1[xm1].to_u32() as i32;
    let ur = r_m1[xp1].to_u32() as i32;
    let bl = r_p1[xm1].to_u32() as i32;
    let br = r_p1[xp1].to_u32() as i32;

    if color == 1 {
        let diag = ul + ur + bl + br;
        let h_val = (8 * (l + r) + 10 * c - 2 * (ll + rr + diag) + (uu + dd) + 8) >> 4;
        let v_val = (8 * (u + d) + 10 * c - 2 * (uu + dd + diag) + (ll + rr) + 8) >> 4;
        let (rv, bv) = if red_row { (h_val, v_val) } else { (v_val, h_val) };
        [
            T::from_u32(rv.clamp(0, max_val) as u32),
            r_0[x0],
            T::from_u32(bv.clamp(0, max_val) as u32),
        ]
    } else {
        let cross = uu + dd + ll + rr;
        let gv = (4 * (u + d + l + r) + 8 * c - 2 * cross + 8) >> 4;
        let ov = (4 * (ul + ur + bl + br) + 12 * c - 3 * cross + 8) >> 4;
        let g = T::from_u32(gv.clamp(0, max_val) as u32);
        let o = T::from_u32(ov.clamp(0, max_val) as u32);
        if color == 0 {
            [r_0[x0], g, o]
        } else {
            [o, g, r_0[x0]]
        }
    }
}

#[inline(always)]
pub(crate) fn reflect_cfa(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < 0 {
        ((-i) as usize).min(len - 1)
    } else if i as usize >= len {
        (2 * len - 2).saturating_sub(i as usize).min(len - 1)
    } else {
        i as usize
    }
}


#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn malvar_row_u16_avx2(
    r_m2: &[u16],
    r_m1: &[u16],
    r_0: &[u16],
    r_p1: &[u16],
    r_p2: &[u16],
    out_row: &mut [u16],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;
    let inner = width - 4;
    let chunks = inner / 8;
    let chroma_mask = if first_is_green {
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0)
    };
    let zero = _mm256_setzero_si256();
    let max_v = _mm256_set1_epi32(65535);
    let eight = _mm256_set1_epi32(8);

    #[inline(always)]
    unsafe fn load8_u16(ptr: *const u16) -> __m256i {
        unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast::<__m128i>())) }
    }

    #[cfg(not(target_os = "android"))]
    let legacy = crate::settings::legacy_malvar();
    #[cfg(target_os = "android")]
    let legacy = false;
    for k in 0..chunks {
        let x = 2 + k * 8;
        unsafe {
            let c = load8_u16(r_0.as_ptr().add(x));
            let u = load8_u16(r_m1.as_ptr().add(x));
            let d = load8_u16(r_p1.as_ptr().add(x));
            let l = load8_u16(r_0.as_ptr().add(x - 1));
            let r = load8_u16(r_0.as_ptr().add(x + 1));
            let uu = load8_u16(r_m2.as_ptr().add(x));
            let dd = load8_u16(r_p2.as_ptr().add(x));
            let ll = load8_u16(r_0.as_ptr().add(x - 2));
            let rr = load8_u16(r_0.as_ptr().add(x + 2));
            let ul = load8_u16(r_m1.as_ptr().add(x - 1));
            let ur = load8_u16(r_m1.as_ptr().add(x + 1));
            let bl = load8_u16(r_p1.as_ptr().add(x - 1));
            let br = load8_u16(r_p1.as_ptr().add(x + 1));

            let ud = _mm256_add_epi32(u, d);
            let lr = _mm256_add_epi32(l, r);
            let uudd = _mm256_add_epi32(uu, dd);
            let llrr = _mm256_add_epi32(ll, rr);
            let cross = _mm256_add_epi32(uudd, llrr);
            let diag = _mm256_add_epi32(_mm256_add_epi32(ul, ur), _mm256_add_epi32(bl, br));

            let g_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(_mm256_add_epi32(ud, lr)), _mm256_slli_epi32::<3>(c)),
                    _mm256_slli_epi32::<1>(cross),
                ),
                eight,
            ));
            let o_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(diag), _mm256_mullo_epi32(c, _mm256_set1_epi32(12))),
                    _mm256_mullo_epi32(cross, _mm256_set1_epi32(3)),
                ),
                eight,
            ));
            let ten_c = _mm256_mullo_epi32(c, _mm256_set1_epi32(10));
            // At green, the distance-two weights are -2 along the interpolation axis and +1 across.
            let (horizontal2, vertical2) = if legacy { (uudd, llrr) } else { (llrr, uudd) };
            let h_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(lr)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, horizontal2)),
                    ),
                    vertical2,
                ),
                eight,
            ));
            let v_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(ud)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, vertical2)),
                    ),
                    horizontal2,
                ),
                eight,
            ));

            let g = _mm256_min_epi32(_mm256_max_epi32(_mm256_blendv_epi8(c, g_at_c, chroma_mask), zero), max_v);
            let (rv, bv) = if red_row {
                (_mm256_blendv_epi8(h_val, c, chroma_mask), _mm256_blendv_epi8(v_val, o_at_c, chroma_mask))
            } else {
                (_mm256_blendv_epi8(v_val, o_at_c, chroma_mask), _mm256_blendv_epi8(h_val, c, chroma_mask))
            };
            let r_cl = _mm256_min_epi32(_mm256_max_epi32(rv, zero), max_v);
            let b_cl = _mm256_min_epi32(_mm256_max_epi32(bv, zero), max_v);

            let mut r_arr = [0i32; 8];
            let mut g_arr = [0i32; 8];
            let mut b_arr = [0i32; 8];
            _mm256_storeu_si256(r_arr.as_mut_ptr().cast::<__m256i>(), r_cl);
            _mm256_storeu_si256(g_arr.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(b_arr.as_mut_ptr().cast::<__m256i>(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dst.add(i * 3) = r_arr[i] as u16;
                *dst.add(i * 3 + 1) = g_arr[i] as u16;
                *dst.add(i * 3 + 2) = b_arr[i] as u16;
            }
        }
    }
    chunks * 8
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn malvar_row_u8_avx2(
    r_m2: &[u8],
    r_m1: &[u8],
    r_0: &[u8],
    r_p1: &[u8],
    r_p2: &[u8],
    out_row: &mut [u8],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;
    let inner = width - 4;
    let chunks = inner / 8;
    let chroma_mask = if first_is_green {
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0)
    };
    let zero = _mm256_setzero_si256();
    let max_v = _mm256_set1_epi32(255);
    let eight = _mm256_set1_epi32(8);

    #[inline(always)]
    unsafe fn load8_u8(ptr: *const u8) -> __m256i {
        unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(ptr.cast::<__m128i>())) }
    }

    #[cfg(not(target_os = "android"))]
    let legacy = crate::settings::legacy_malvar();
    #[cfg(target_os = "android")]
    let legacy = false;
    for k in 0..chunks {
        let x = 2 + k * 8;
        unsafe {
            let c = load8_u8(r_0.as_ptr().add(x));
            let u = load8_u8(r_m1.as_ptr().add(x));
            let d = load8_u8(r_p1.as_ptr().add(x));
            let l = load8_u8(r_0.as_ptr().add(x - 1));
            let r = load8_u8(r_0.as_ptr().add(x + 1));
            let uu = load8_u8(r_m2.as_ptr().add(x));
            let dd = load8_u8(r_p2.as_ptr().add(x));
            let ll = load8_u8(r_0.as_ptr().add(x - 2));
            let rr = load8_u8(r_0.as_ptr().add(x + 2));
            let ul = load8_u8(r_m1.as_ptr().add(x - 1));
            let ur = load8_u8(r_m1.as_ptr().add(x + 1));
            let bl = load8_u8(r_p1.as_ptr().add(x - 1));
            let br = load8_u8(r_p1.as_ptr().add(x + 1));

            let ud = _mm256_add_epi32(u, d);
            let lr = _mm256_add_epi32(l, r);
            let uudd = _mm256_add_epi32(uu, dd);
            let llrr = _mm256_add_epi32(ll, rr);
            let cross = _mm256_add_epi32(uudd, llrr);
            let diag = _mm256_add_epi32(_mm256_add_epi32(ul, ur), _mm256_add_epi32(bl, br));

            let g_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(_mm256_add_epi32(ud, lr)), _mm256_slli_epi32::<3>(c)),
                    _mm256_slli_epi32::<1>(cross),
                ),
                eight,
            ));
            let o_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(diag), _mm256_mullo_epi32(c, _mm256_set1_epi32(12))),
                    _mm256_mullo_epi32(cross, _mm256_set1_epi32(3)),
                ),
                eight,
            ));
            let ten_c = _mm256_mullo_epi32(c, _mm256_set1_epi32(10));
            // At green, the distance-two weights are -2 along the interpolation axis and +1 across.
            let (horizontal2, vertical2) = if legacy { (uudd, llrr) } else { (llrr, uudd) };
            let h_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(lr)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, horizontal2)),
                    ),
                    vertical2,
                ),
                eight,
            ));
            let v_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(ud)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, vertical2)),
                    ),
                    horizontal2,
                ),
                eight,
            ));

            let g = _mm256_min_epi32(_mm256_max_epi32(_mm256_blendv_epi8(c, g_at_c, chroma_mask), zero), max_v);
            let (rv, bv) = if red_row {
                (_mm256_blendv_epi8(h_val, c, chroma_mask), _mm256_blendv_epi8(v_val, o_at_c, chroma_mask))
            } else {
                (_mm256_blendv_epi8(v_val, o_at_c, chroma_mask), _mm256_blendv_epi8(h_val, c, chroma_mask))
            };
            let r_cl = _mm256_min_epi32(_mm256_max_epi32(rv, zero), max_v);
            let b_cl = _mm256_min_epi32(_mm256_max_epi32(bv, zero), max_v);

            let mut r_arr = [0i32; 8];
            let mut g_arr = [0i32; 8];
            let mut b_arr = [0i32; 8];
            _mm256_storeu_si256(r_arr.as_mut_ptr().cast::<__m256i>(), r_cl);
            _mm256_storeu_si256(g_arr.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(b_arr.as_mut_ptr().cast::<__m256i>(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dst.add(i * 3) = r_arr[i] as u8;
                *dst.add(i * 3 + 1) = g_arr[i] as u8;
                *dst.add(i * 3 + 2) = b_arr[i] as u8;
            }
        }
    }
    chunks * 8
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn malvar_row_u16_neon(
    r_m2: &[u16],
    r_m1: &[u16],
    r_0: &[u16],
    r_p1: &[u16],
    r_p2: &[u16],
    out_row: &mut [u16],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;
    let inner = width - 4;
    let chunks = inner / 4;
    let mask_arr: [u32; 4] = if first_is_green { [0, !0, 0, !0] } else { [!0, 0, !0, 0] };
    let chroma_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };
    let zero = unsafe { vdupq_n_s32(0) };
    let max_v = unsafe { vdupq_n_s32(65535) };
    let eight = unsafe { vdupq_n_s32(8) };

    #[inline(always)]
    unsafe fn load4_u16(ptr: *const u16) -> int32x4_t {
        unsafe { vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ptr))) }
    }

    #[cfg(not(target_os = "android"))]
    let legacy = crate::settings::legacy_malvar();
    #[cfg(target_os = "android")]
    let legacy = false;
    for k in 0..chunks {
        let x = 2 + k * 4;
        unsafe {
            let c = load4_u16(r_0.as_ptr().add(x));
            let u = load4_u16(r_m1.as_ptr().add(x));
            let d = load4_u16(r_p1.as_ptr().add(x));
            let l = load4_u16(r_0.as_ptr().add(x - 1));
            let r = load4_u16(r_0.as_ptr().add(x + 1));
            let uu = load4_u16(r_m2.as_ptr().add(x));
            let dd = load4_u16(r_p2.as_ptr().add(x));
            let ll = load4_u16(r_0.as_ptr().add(x - 2));
            let rr = load4_u16(r_0.as_ptr().add(x + 2));
            let ul = load4_u16(r_m1.as_ptr().add(x - 1));
            let ur = load4_u16(r_m1.as_ptr().add(x + 1));
            let bl = load4_u16(r_p1.as_ptr().add(x - 1));
            let br = load4_u16(r_p1.as_ptr().add(x + 1));

            let ud = vaddq_s32(u, d);
            let lr = vaddq_s32(l, r);
            let uudd = vaddq_s32(uu, dd);
            let llrr = vaddq_s32(ll, rr);
            let cross = vaddq_s32(uudd, llrr);
            let diag = vaddq_s32(vaddq_s32(ul, ur), vaddq_s32(bl, br));

            let g_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(vaddq_s32(ud, lr)), vshlq_n_s32::<3>(c)), vshlq_n_s32::<1>(cross)),
                eight,
            ));
            let o_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(diag), vmulq_n_s32(c, 12)), vmulq_n_s32(cross, 3)),
                eight,
            ));
            let ten_c = vmulq_n_s32(c, 10);
            // At green, the distance-two weights are -2 along the interpolation axis and +1 across.
            let (horizontal2, vertical2) = if legacy { (uudd, llrr) } else { (llrr, uudd) };
            let h_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(lr)), vshlq_n_s32::<1>(vaddq_s32(diag, horizontal2))), vertical2),
                eight,
            ));
            let v_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(ud)), vshlq_n_s32::<1>(vaddq_s32(diag, vertical2))), horizontal2),
                eight,
            ));

            let g = vminq_s32(vmaxq_s32(vbslq_s32(chroma_mask, g_at_c, c), zero), max_v);
            let (rv, bv) = if red_row {
                (vbslq_s32(chroma_mask, c, h_val), vbslq_s32(chroma_mask, o_at_c, v_val))
            } else {
                (vbslq_s32(chroma_mask, o_at_c, v_val), vbslq_s32(chroma_mask, c, h_val))
            };
            let r_cl = vminq_s32(vmaxq_s32(rv, zero), max_v);
            let b_cl = vminq_s32(vmaxq_s32(bv, zero), max_v);

            let mut ra = [0i32; 4];
            let mut ga = [0i32; 4];
            let mut ba = [0i32; 4];
            vst1q_s32(ra.as_mut_ptr(), r_cl);
            vst1q_s32(ga.as_mut_ptr(), g);
            vst1q_s32(ba.as_mut_ptr(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dst.add(i * 3) = ra[i] as u16;
                *dst.add(i * 3 + 1) = ga[i] as u16;
                *dst.add(i * 3 + 2) = ba[i] as u16;
            }
        }
    }
    chunks * 4
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn malvar_row_u8_neon(
    r_m2: &[u8],
    r_m1: &[u8],
    r_0: &[u8],
    r_p1: &[u8],
    r_p2: &[u8],
    out_row: &mut [u8],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;
    let inner = width - 4;
    let chunks = inner / 4;
    let mask_arr: [u32; 4] = if first_is_green { [0, !0, 0, !0] } else { [!0, 0, !0, 0] };
    let chroma_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };
    let zero = unsafe { vdupq_n_s32(0) };
    let max_v = unsafe { vdupq_n_s32(255) };
    let eight = unsafe { vdupq_n_s32(8) };

    #[inline(always)]
    unsafe fn load4_u8(ptr: *const u8) -> int32x4_t {
        unsafe {
            let b = [
                i32::from(*ptr),
                i32::from(*ptr.add(1)),
                i32::from(*ptr.add(2)),
                i32::from(*ptr.add(3)),
            ];
            vld1q_s32(b.as_ptr())
        }
    }

    #[cfg(not(target_os = "android"))]
    let legacy = crate::settings::legacy_malvar();
    #[cfg(target_os = "android")]
    let legacy = false;
    for k in 0..chunks {
        let x = 2 + k * 4;
        unsafe {
            let c = load4_u8(r_0.as_ptr().add(x));
            let u = load4_u8(r_m1.as_ptr().add(x));
            let d = load4_u8(r_p1.as_ptr().add(x));
            let l = load4_u8(r_0.as_ptr().add(x - 1));
            let r = load4_u8(r_0.as_ptr().add(x + 1));
            let uu = load4_u8(r_m2.as_ptr().add(x));
            let dd = load4_u8(r_p2.as_ptr().add(x));
            let ll = load4_u8(r_0.as_ptr().add(x - 2));
            let rr = load4_u8(r_0.as_ptr().add(x + 2));
            let ul = load4_u8(r_m1.as_ptr().add(x - 1));
            let ur = load4_u8(r_m1.as_ptr().add(x + 1));
            let bl = load4_u8(r_p1.as_ptr().add(x - 1));
            let br = load4_u8(r_p1.as_ptr().add(x + 1));

            let ud = vaddq_s32(u, d);
            let lr = vaddq_s32(l, r);
            let uudd = vaddq_s32(uu, dd);
            let llrr = vaddq_s32(ll, rr);
            let cross = vaddq_s32(uudd, llrr);
            let diag = vaddq_s32(vaddq_s32(ul, ur), vaddq_s32(bl, br));

            let g_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(vaddq_s32(ud, lr)), vshlq_n_s32::<3>(c)), vshlq_n_s32::<1>(cross)),
                eight,
            ));
            let o_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(diag), vmulq_n_s32(c, 12)), vmulq_n_s32(cross, 3)),
                eight,
            ));
            let ten_c = vmulq_n_s32(c, 10);
            // At green, the distance-two weights are -2 along the interpolation axis and +1 across.
            let (horizontal2, vertical2) = if legacy { (uudd, llrr) } else { (llrr, uudd) };
            let h_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(lr)), vshlq_n_s32::<1>(vaddq_s32(diag, horizontal2))), vertical2),
                eight,
            ));
            let v_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(ud)), vshlq_n_s32::<1>(vaddq_s32(diag, vertical2))), horizontal2),
                eight,
            ));

            let g = vminq_s32(vmaxq_s32(vbslq_s32(chroma_mask, g_at_c, c), zero), max_v);
            let (rv, bv) = if red_row {
                (vbslq_s32(chroma_mask, c, h_val), vbslq_s32(chroma_mask, o_at_c, v_val))
            } else {
                (vbslq_s32(chroma_mask, o_at_c, v_val), vbslq_s32(chroma_mask, c, h_val))
            };
            let r_cl = vminq_s32(vmaxq_s32(rv, zero), max_v);
            let b_cl = vminq_s32(vmaxq_s32(bv, zero), max_v);

            let mut ra = [0i32; 4];
            let mut ga = [0i32; 4];
            let mut ba = [0i32; 4];
            vst1q_s32(ra.as_mut_ptr(), r_cl);
            vst1q_s32(ga.as_mut_ptr(), g);
            vst1q_s32(ba.as_mut_ptr(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dst.add(i * 3) = ra[i] as u8;
                *dst.add(i * 3 + 1) = ga[i] as u8;
                *dst.add(i * 3 + 2) = ba[i] as u8;
            }
        }
    }
    chunks * 4
}

pub(crate) fn demosaic_malvar_rows<T: Sample>(
    src: &[T],
    dst_rows: &mut [T],
    y_start: usize,
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
    use_simd: bool,
) {
    let stride = width * 3;
    let row_count = dst_rows.len() / stride;
    for dy in 0..row_count {
        let y = y_start + dy;
        let ym2 = reflect_cfa(y as isize - 2, height);
        let ym1 = reflect_cfa(y as isize - 1, height);
        let yp1 = reflect_cfa(y as isize + 1, height);
        let yp2 = reflect_cfa(y as isize + 2, height);
        let r_m2 = &src[ym2 * width..(ym2 + 1) * width];
        let r_m1 = &src[ym1 * width..(ym1 + 1) * width];
        let r_0 = &src[y * width..(y + 1) * width];
        let r_p1 = &src[yp1 * width..(yp1 + 1) * width];
        let r_p2 = &src[yp2 * width..(yp2 + 1) * width];

        let out_row = &mut dst_rows[dy * stride..(dy + 1) * stride];
        let row_colors = &colors[(y % 2) * 2..][..2];
        let red_row = row_colors.contains(&0);
        let first_is_green = row_colors[0] == 1;

        for x in 0..2.min(width) {
            let rgb = malvar_pixel(
                r_m2, r_m1, r_0, r_p1, r_p2,
                reflect_cfa(x as isize - 2, width),
                reflect_cfa(x as isize - 1, width),
                x,
                reflect_cfa(x as isize + 1, width),
                reflect_cfa(x as isize + 2, width),
                row_colors[x % 2],
                red_row,
                max_val,
            );
            out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
        }

        if width > 4 {
            let done = T::malvar_row_simd(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
            if done < width - 4 {
                let start = 2 + done;
                for x in start..width - 2 {
                    let rgb = malvar_pixel(
                        r_m2, r_m1, r_0, r_p1, r_p2,
                        x - 2, x - 1, x, x + 1, x + 2,
                        row_colors[x % 2], red_row, max_val,
                    );
                    out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
                }
            }
        }

        for x in (width.saturating_sub(2)).max(2)..width {
            let rgb = malvar_pixel(
                r_m2, r_m1, r_0, r_p1, r_p2,
                reflect_cfa(x as isize - 2, width),
                reflect_cfa(x as isize - 1, width),
                x,
                reflect_cfa(x as isize + 1, width),
                reflect_cfa(x as isize + 2, width),
                row_colors[x % 2],
                red_row,
                max_val,
            );
            out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
        }
    }
}

/// Compute the exact Malvar pixels used by the white balance sampling lattice.
/// # Safety
/// Supply separate raw and RGB16 buffers for width*height and
/// 3*ceil(width/step)*ceil(height/step) samples respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_malvar_grid_u16_v1(
    raw: *const u16, grid: *mut u16, width: usize, height: usize, pattern: usize, step: usize,
) -> i32 {
    if step == 0 { return -1; }
    let Some(colors) = super::bayer_colors(pattern) else { return -1 };
    let Some(n) = crate::checked_samples(width, height, 1) else { return -1 };
    let (sw, sh) = (width.div_ceil(step), height.div_ceil(step));
    let Some(len) = crate::checked_samples(sw, sh, 3) else { return -1 };
    let Some(src) = (unsafe { crate::ffi_slice(raw, n) }) else { return -1 };
    let Some(dst) = (unsafe { crate::ffi_slice_mut(grid, len) }) else { return -1 };
    // Use the identical row kernel for the grid and final frame. Its SIMD
    // interior and scalar edges must agree with the standalone Malvar path.
    let avx2 = crate::has_avx2();
    crate::parallel_rows_mut(dst, sw * 3, sh, width * sh, 65_536, |start, rows| {
        let mut line = vec![0u16; width * 3];
        for (dy, row) in rows.chunks_exact_mut(sw * 3).enumerate() {
            let y = (start + dy) * step;
            demosaic_malvar_rows(src, &mut line, y, width, height, colors, 65535, avx2);
            for (dst, src) in row.chunks_exact_mut(3).zip(line.chunks_exact(3).step_by(step)) {
                dst.copy_from_slice(src);
            }
        }
    });
    0
}

fn demosaic_malvar<T: Sample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
) {
    let use_simd = crate::has_avx2();

    let stride = width * 3;
    crate::parallel_rows_mut(dst, stride, height, width * height, 262_144, |y0, chunk| {
        demosaic_malvar_rows(src, chunk, y0, width, height, colors, max_val, use_simd);
    });
}

/// 5x5 Malvar-He-Cutler (HQ Linear) Bayer conversion to interleaved RGB (8- or 16-bit).
///
/// # Safety
/// The buffers must be aligned for the sample type, contiguous and disjoint,
/// and contain width * height input samples and three times as many output samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_malvar_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    unsafe {
        super::demosaic_ffi_common(
            src, dst, width, height, pattern, sample_bytes,
            |s, d, w, h, c| demosaic_malvar(s, d, w, h, c, 255),
            |s, d, w, h, c| demosaic_malvar(s, d, w, h, c, 65535),
        )
    }
}



#[cfg(test)]
mod grid_tests {
    use super::*;

    #[test]
    fn distance_two_at_green_uses_interpolation_axis() {
        let mut raw = [100u8; 21 * 5];
        raw[2 * 21 + 5] = 180;
        let mut rgb = [0u8; 21 * 3];
        for simd in [false, crate::has_avx2()] {
            demosaic_malvar_rows(&raw, &mut rgb, 2, 21, 5, [0, 1, 1, 2], 255, simd);
            assert_eq!(&rgb[9..12], &[90, 100, 105]);
        }
    }

    #[test]
    fn odd_steps_match_full_rows_at_green_sites_and_edges() {
        let (w, h) = (53usize, 37usize);
        let raw: Vec<u16> = (0..w*h).map(|i| ((i * 41 + i / 3) % 1024) as u16).collect();
        let mut full = vec![0u16; w*h*3];
        for pattern in 0..4 {
            demosaic_malvar(&raw, &mut full, w, h, super::super::PATTERNS[pattern], 65535);
            for step in [2, 3, 5, 9] {
                let mut grid = vec![0u16; w.div_ceil(step)*h.div_ceil(step)*3];
                let rc = unsafe { mars_isp_malvar_grid_u16_v1(raw.as_ptr(), grid.as_mut_ptr(), w, h, pattern, step) };
                assert_eq!(rc, 0);
                for (i, p) in grid.chunks_exact(3).enumerate() {
                    let x = i % w.div_ceil(step) * step;
                    let y = i / w.div_ceil(step) * step;
                    let start = (y*w+x)*3;
                    assert_eq!(p, &full[start..start+3]);
                }
            }
        }
    }
}
