
pub(crate) const PATTERNS: [[usize; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

pub(crate) fn bayer_colors(pattern: usize) -> Option<[usize; 4]> {
    PATTERNS.get(pattern).copied()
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
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            return unsafe {
                ea_demosaic::demosaic_row_u8_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe {
                ea_demosaic::demosaic_row_u8_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
        0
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
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_simd && width >= 12 {
            return unsafe { malvar_demosaic::malvar_row_u8_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 8 {
            return unsafe { malvar_demosaic::malvar_row_u8_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
        0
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
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            return unsafe {
                ea_demosaic::demosaic_row_u16_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe {
                ea_demosaic::demosaic_row_u16_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
        0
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
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_simd && width >= 12 {
            return unsafe { malvar_demosaic::malvar_row_u16_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 8 {
            return unsafe { malvar_demosaic::malvar_row_u16_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
        0
    }
}


mod ea_demosaic;
mod malvar_demosaic;
mod raw_pack;

#[allow(unused_imports)]
pub use ea_demosaic::mars_isp_demosaic_v1;
pub(crate) use ea_demosaic::demosaic_u8_single_row;
#[allow(unused_imports)]
pub use malvar_demosaic::mars_isp_demosaic_malvar_v1;
pub(crate) use malvar_demosaic::reflect_cfa;
#[allow(unused_imports)]
pub use raw_pack::{
    mars_isp_bayer_cells_v1, mars_isp_dpc_u16_to_f32_v1, mars_isp_dpc_u16_v1, mars_isp_dpc_v1,
    mars_isp_unpack_mono10_v1,
};
