//! Post-processing filters: purple-fringe suppression and chroma denoising.


pub(super) use crate::clamp_idx;


mod defringe_simd;
mod defringe;
mod chroma_denoise;
mod shading_mask;

#[allow(unused_imports)]
pub use defringe::{mars_isp_defringe_v1, mars_isp_defringe_v2};
#[allow(unused_imports)]
pub use chroma_denoise::{
    mars_isp_denoise_chroma_v1, mars_isp_denoise_chroma_v2, mars_isp_denoise_chroma_v3,
};
#[allow(unused_imports)]
pub use shading_mask::{mars_isp_mask_ring_v1, mars_isp_radial_shade_v1};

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

    #[test]
    fn fused_reuse_matches_separate_filters_across_frames() {
        for (w, h, scale, floor, seed) in [
            (513, 97, 4, 1, 13), (513, 97, 4, 0, 7), (513, 33, 1, 0, 9),
            (256, 64, 4, 0, 31), (259, 65, 3, 1, 23), (513, 97, 4, 1, 13),
            (1025, 273, 4, 1, 123), (4097, 9, 4, 0, 19),
        ] {
            let cfg = chroma_denoise::ChromaDenoiseConfig {
                gray_floor: floor,
                ..Default::default()
            };
            let src: Vec<u8> = (0..w * h * 3)
                .map(|i| ((i * seed) ^ (i >> 5)) as u8)
                .collect();
            let mut reference = vec![0; src.len()];
            let mut actual = vec![0; src.len()];
            unsafe {
                assert_eq!(mars_isp_denoise_chroma_v3(
                    src.as_ptr(), reference.as_mut_ptr(), w, h, scale, &cfg, 1,
                ), 0);
                assert_eq!(mars_isp_defringe_v2(
                    reference.as_mut_ptr(), w, h, 0.85, core::ptr::null(), 1,
                ), 0);
                assert_eq!(defringe::mars_isp_chroma_defringe_v1(
                    src.as_ptr(), actual.as_mut_ptr(), w, h, scale, &cfg, 0.85, core::ptr::null(), 1,
                ), 0);
            }
            assert!(reference == actual, "{w}x{h} scale={scale} gray_floor={floor}");
        }
    }

    #[test]
    fn chroma_defringe_matches_sequential() {
        let (w, h) = (320, 180);
        let mut src = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                src[i] = ((x * 3 + y) & 255) as u8;
                src[i + 1] = ((x + y * 2) & 255) as u8;
                src[i + 2] = (((x ^ y) * 5) & 255) as u8;
            }
        }
        // Inject bright highlight + magenta fringe
        for y in 60..72 {
            for x in 100..120 {
                let i = (y * w + x) * 3;
                src[i] = 250;
                src[i + 1] = if x < 110 { 250 } else { 150 };
                src[i + 2] = 250;
            }
        }

        let mut seq = vec![0u8; src.len()];
        let mut fused = vec![0u8; src.len()];
        unsafe {
            assert_eq!(mars_isp_denoise_chroma_v3(src.as_ptr(), seq.as_mut_ptr(), w, h, 4, core::ptr::null(), 1), 0);
            assert_eq!(mars_isp_defringe_v2(seq.as_mut_ptr(), w, h, 0.85, core::ptr::null(), 1), 0);
            assert_eq!(
                defringe::mars_isp_chroma_defringe_v1(
                    src.as_ptr(), fused.as_mut_ptr(), w, h, 4, core::ptr::null(), 0.85, core::ptr::null(), 1,
                ),
                0
            );
        }
        assert_eq!(fused, seq);
    }
}
