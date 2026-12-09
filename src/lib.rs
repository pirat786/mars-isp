#![cfg_attr(target_os = "android", no_std)]

#[cfg(target_os = "android")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod aravis;

mod bayer;
#[cfg(not(target_os = "android"))]
mod jpeg_enc;
#[cfg(not(target_os = "android"))]
mod png;

#[cfg(not(target_os = "android"))]
mod demosaic_hq;
#[cfg(not(target_os = "android"))]
pub use demosaic_hq::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

#[cfg(not(target_os = "android"))]
mod post;

#[cfg(not(target_os = "android"))]
mod geometry;
#[cfg(not(target_os = "android"))]
pub use geometry::{
    mars_isp_align_sad_v1, mars_isp_blend_feather_v1, mars_isp_fisheye_maps_v1,
    mars_isp_polar_maps_v1, mars_isp_polar_unwrap_v1, mars_isp_remap_v1, mars_isp_resize_v1,
    mars_isp_rotate_v1,
};

#[cfg(not(target_os = "android"))]
mod raw_extra;

#[cfg(not(target_os = "android"))]
mod filters;
#[cfg(not(target_os = "android"))]
pub use filters::{
    mars_isp_gaussian_blur_v1, mars_isp_morph_v1, mars_isp_noise_sigma_v1,
    mars_isp_richardson_lucy_v1, mars_isp_sobel_v1, mars_isp_temporal_denoise_bgra_v1,
};
#[cfg(not(target_os = "android"))]
pub use raw_extra::{
    mars_isp_black_level_v1, mars_isp_denoise_bayer_v1, mars_isp_estimate_cfa_black_v1,
    mars_isp_hotpix_cfa_v1, mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1,
};
#[allow(unused_imports)]
pub use bayer::mars_isp_dpc_u16_to_f32_v1;

/// Return the native library ABI version (currently 3).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_abi_version() -> u32 {
    3
}

#[cfg(target_arch = "aarch64")]
mod neon;

#[inline(always)]
pub(crate) fn median9_f32(mut v: [f32; 9]) -> f32 {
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

pub(crate) fn parallel_threads(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = (rows, pixels, min_pixels);
        return 1;
    }
    #[cfg(not(target_os = "android"))]
    {
        if rows < 128 || pixels < min_pixels {
            return 1;
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(rows)
    }
}

pub(crate) fn parallel_rows_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    buf: &mut [T],
    row_elems: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && row_elems > 0 {
        let rows_per = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, chunk) in buf.chunks_mut(rows_per * row_elems).enumerate() {
                let y0 = t_idx * rows_per;
                let f_ref = &f;
                scope.spawn(move || f_ref(y0, chunk));
            }
        });
    } else {
        f(0, buf);
    }
}

pub(crate) fn parallel_zip_rows<S: Sync, D: Send, F: Fn(usize, &[S], &mut [D]) + Sync>(
    src: &[S],
    dst: &mut [D],
    src_row: usize,
    dst_row: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && src_row > 0 && dst_row > 0 {
        let rows_per = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, (sc, dc)) in src
                .chunks(rows_per * src_row)
                .zip(dst.chunks_mut(rows_per * dst_row))
                .enumerate()
            {
                let y0 = t_idx * rows_per;
                let f_ref = &f;
                scope.spawn(move || f_ref(y0, sc, dc));
            }
        });
    } else {
        f(0, src, dst);
    }
}


mod stream_isp;
pub use stream_isp::{call_camera_isp_apply_v1, mars_isp_apply_flipped_v1};

mod still_finish;
pub use still_finish::{
    mars_isp_still_finish_u16_v1, mars_isp_still_finish_v1, mars_isp_still_finish_v2,
    mars_isp_still_finish_v3,
};

mod color_ops;
#[cfg(not(target_os = "android"))]
pub use color_ops::{
    mars_isp_auto_wb_lift_u16_v1, mars_isp_auto_wb_lift_v1, mars_isp_auto_wb_lift_v2,
    mars_isp_flip_rgb_v1, mars_isp_frame_stats_v1, mars_isp_neutralize_clipped_v1,
    mars_isp_srgb_lut_v1,
};
