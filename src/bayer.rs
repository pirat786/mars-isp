
pub(crate) const PATTERNS: [[usize; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

/// `(y, x)` offsets within a 2x2 Bayer cell for `(R, Gr, Gb, B)` indexed by pattern `0..=3`.
pub(crate) const CFA_OFFSETS: [[(usize, usize); 4]; 4] = [
    [(0, 0), (0, 1), (1, 0), (1, 1)], // 0: RGGB
    [(1, 1), (0, 1), (1, 0), (0, 0)], // 1: BGGR
    [(0, 1), (0, 0), (1, 1), (1, 0)], // 2: GRBG
    [(1, 0), (0, 0), (1, 1), (0, 1)], // 3: GBRG
];

pub(crate) fn bayer_colors(pattern: usize) -> Option<[usize; 4]> {
    PATTERNS.get(pattern).copied()
}

pub(crate) fn cfa_offsets(pattern: usize) -> Option<[(usize, usize); 4]> {
    CFA_OFFSETS.get(pattern).copied()
}

pub(crate) trait Sample: Copy + Default + Send + Sync {
    fn to_u32(self) -> u32;
    fn from_u32(v: u32) -> Self;
    fn demosaic_row_simd(
        _top: &[Self],
        _row: &[Self],
        _bottom: &[Self],
        _inner_dst: &mut [Self],
        _inner_px: usize,
        _red_row: bool,
        _first_is_green: bool,
        _use_simd: bool,
    ) -> usize {
        0
    }
    fn malvar_row_simd(
        _r_m2: &[Self],
        _r_m1: &[Self],
        _r_0: &[Self],
        _r_p1: &[Self],
        _r_p2: &[Self],
        _out_row: &mut [Self],
        _width: usize,
        _red_row: bool,
        _first_is_green: bool,
        _use_simd: bool,
    ) -> usize {
        0
    }
}

impl Sample for u8 {
    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }
    #[inline(always)]
    fn demosaic_row_simd(
        top: &[Self],
        row: &[Self],
        bottom: &[Self],
        inner_dst: &mut [Self],
        inner_px: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        if !use_simd || inner_px < 16 {
            return 0;
        }
        crate::simd_dispatch!(use_simd;
            avx2 => unsafe {
                ea_demosaic::demosaic_row_u8_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            },
            neon => unsafe {
                ea_demosaic::demosaic_row_u8_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            },
            fallback => 0,
        )
    }
    #[inline(always)]
    fn malvar_row_simd(
        r_m2: &[Self],
        r_m1: &[Self],
        r_0: &[Self],
        r_p1: &[Self],
        r_p2: &[Self],
        out_row: &mut [Self],
        width: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        crate::simd_dispatch!(use_simd && width >= 12;
            avx2 => unsafe { malvar_demosaic::malvar_row_u8_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) },
            neon => if width >= 8 {
                unsafe { malvar_demosaic::malvar_row_u8_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) }
            } else {
                0
            },
            fallback => {
                let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green);
                0
            },
        )
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u16
    }
    #[inline(always)]
    fn demosaic_row_simd(
        top: &[Self],
        row: &[Self],
        bottom: &[Self],
        inner_dst: &mut [Self],
        inner_px: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        if !use_simd || inner_px < 16 {
            return 0;
        }
        crate::simd_dispatch!(use_simd;
            avx2 => unsafe {
                ea_demosaic::demosaic_row_u16_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            },
            neon => unsafe {
                ea_demosaic::demosaic_row_u16_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            },
            fallback => 0,
        )
    }
    #[inline(always)]
    fn malvar_row_simd(
        r_m2: &[Self],
        r_m1: &[Self],
        r_0: &[Self],
        r_p1: &[Self],
        r_p2: &[Self],
        out_row: &mut [Self],
        width: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        crate::simd_dispatch!(use_simd && width >= 12;
            avx2 => unsafe { malvar_demosaic::malvar_row_u16_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) },
            neon => if width >= 8 {
                unsafe { malvar_demosaic::malvar_row_u16_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) }
            } else {
                0
            },
            fallback => {
                let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green);
                0
            },
        )
    }
}


pub(super) unsafe fn demosaic_ffi_common(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
    run_u8: fn(&[u8], &mut [u8], usize, usize, [usize; 4]),
    run_u16: fn(&[u16], &mut [u16], usize, usize, [usize; 4]),
) -> i32 {
    let Some(colors) = bayer_colors(pattern) else {
        return -1;
    };
    let Some(pixels) = crate::checked_samples(width, height, 1) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, pixels) }, unsafe { crate::ffi_slice_mut(dst, samples) }) else {
                return -1;
            };
            run_u8(s, d, width, height, colors);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), pixels) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), samples) }) else {
                return -1;
            };
            run_u16(s, d, width, height, colors);
            0
        }
        _ => -1,
    }
}

#[cfg(not(target_os = "android"))]
mod ahd;
mod dpc;
mod ea_demosaic;
#[cfg(not(target_os = "android"))]
mod hq;
pub(crate) mod malvar_demosaic;
mod raw_pack;
#[cfg(not(target_os = "android"))]
mod rcd;

#[cfg(not(target_os = "android"))]
pub use hq::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

#[allow(unused_imports)]
pub use dpc::{mars_isp_dpc_u8_v1, mars_isp_dpc_u16_to_f32_v1, mars_isp_dpc_u16_v1, mars_isp_dpc_v1};
#[allow(unused_imports)]
pub use ea_demosaic::mars_isp_demosaic_v1;
pub(crate) use ea_demosaic::demosaic_u8_single_row;
#[allow(unused_imports)]
pub use malvar_demosaic::mars_isp_demosaic_malvar_v1;
pub(crate) use malvar_demosaic::reflect_cfa;
#[allow(unused_imports)]
pub use raw_pack::{mars_isp_bayer_cells_v1, mars_isp_unpack_mono10_v1};
