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
pub(crate) type ImageDecodeVisitor = Option<
    unsafe extern "C" fn(
        data: *const u8,
        len: usize,
        width: usize,
        height: usize,
        channels: usize,
        sample_bytes: usize,
        context: *mut core::ffi::c_void,
    ),
>;

#[cfg(not(target_os = "android"))]
mod codecs;

#[cfg(not(target_os = "android"))]
mod post;

#[cfg(not(target_os = "android"))]
mod geometry;
#[cfg(not(target_os = "android"))]
mod fused;
#[cfg(not(target_os = "android"))]
mod stitch;
#[cfg(not(target_os = "android"))]
pub use geometry::{
    mars_isp_align_sad_v1, mars_isp_blend_feather_v1, mars_isp_crop_v1, mars_isp_fisheye_maps_v1,
    mars_isp_flip_v1, mars_isp_pad_v1, mars_isp_polar_maps_v1, mars_isp_polar_unwrap_v1,
    mars_isp_remap_v1, mars_isp_resize_v1, mars_isp_rotate90_v1, mars_isp_rotate_v1,
    mars_isp_transpose_v1,
};
#[cfg(not(target_os = "android"))]
pub use stitch::{
    mars_isp_stitch_quality_v1, FrameQuality, QualityLimits,
    mars_isp_close_panorama_v1, mars_isp_estimate_rotation_v1,
    mars_isp_stitch_align_horizontal_sectors_v1, mars_isp_stitch_align_sad_v1,
    mars_isp_stitch_align_vertical_sectors_v1, mars_isp_stitch_equalize_ramp_v1,
    mars_isp_stitch_fixed_to_png_v1, mars_isp_stitch_fixed_to_raw_v1,
    mars_isp_stitch_fixed_v1, mars_isp_stitch_free_v1, mars_isp_stitch_placed_v1,
    mars_isp_stitch_pyramid_v1, PyramidPlacement,
    mars_isp_stitch_sad_v1, mars_isp_stitch_vertical_seam_v1,
};

#[cfg(not(target_os = "android"))]
mod raw;

#[cfg(not(target_os = "android"))]
mod cv;
#[cfg(not(target_os = "android"))]
mod median;
#[cfg(not(target_os = "android"))]
pub use cv::{
    mars_isp_clahe_v1, mars_isp_copy_masked_v1, mars_isp_filter2d_v1, mars_isp_gaussian_blur_v1,
    mars_isp_in_range_v1, mars_isp_integral_v1, mars_isp_laplacian_v1, mars_isp_match_template_v1,
    mars_isp_phase_correlate_v1,
    mars_isp_median_blur_v1, mars_isp_morph_v1, mars_isp_noise_sigma_v1,
    mars_isp_richardson_lucy_v1, mars_isp_sobel_v1, mars_isp_temporal_denoise_bgra_v1,
    mars_isp_threshold_v1,
};
#[cfg(not(target_os = "android"))]
pub use raw::{
    mars_isp_black_level_v1, mars_isp_defect_map_u16_v1, mars_isp_denoise_bayer_v1, mars_isp_denoise_bayer_v2,
    mars_isp_estimate_cfa_black_v1, mars_isp_estimate_cfa_black_v2, mars_isp_hotpix_cfa_v1,
    mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1, mars_isp_sharpen_y_v2, mars_isp_stack_accum_u16_v1,
};
#[cfg(not(target_os = "android"))]
pub use bayer::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};
#[allow(unused_imports)]
pub use bayer::{mars_isp_dpc_u8_v1, mars_isp_dpc_u16_to_f32_v1, mars_isp_dpc_u16_v1};

/// Return the native library ABI version (currently 4).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_abi_version() -> u32 {
    4
}

#[cfg(not(target_os = "android"))]
static MAX_THREADS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(not(target_os = "android"))]
pub(crate) fn resolve_max_threads() -> usize {
    let local = settings::current().threads;
    if local > 0 { return local as usize; }
    let explicit = MAX_THREADS.load(core::sync::atomic::Ordering::Relaxed);
    if explicit > 0 {
        return explicit;
    }
    static ENV_THREADS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env_val = *ENV_THREADS.get_or_init(|| {
        std::env::var("MARS_ISP_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
    });
    if let Some(n) = env_val {
        return n;
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    #[cfg(windows)]
    if let Some(limit) = windows_affinity_limit() {
        return available.min(limit);
    }
    available
}

// On Windows, available_parallelism can report all logical CPUs even for
// a restricted process. An unrestricted group must not cap a multi-group host.
#[cfg(windows)]
fn windows_affinity_limit() -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetProcessAffinityMask(
            process: *mut core::ffi::c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
    }
    let (mut process, mut system) = (0, 0);
    // The pseudo-handle is borrowed, and both masks live through the call.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) };
    (ok != 0 && process != 0 && process != system).then(|| process.count_ones() as usize)
}

/// Set the maximum parallelism including the calling thread (`0` resets to auto/env). Returns the effective limit.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_set_num_threads_v1(n: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = n;
        return 1;
    }
    #[cfg(not(target_os = "android"))]
    {
        MAX_THREADS.store(n, core::sync::atomic::Ordering::Relaxed);
        resolve_max_threads()
    }
}

/// Return the effective maximum parallelism including the calling thread.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_get_num_threads_v1() -> usize {
    #[cfg(target_os = "android")]
    {
        1
    }
    #[cfg(not(target_os = "android"))]
    {
        resolve_max_threads()
    }
}

/// Return `true` when AVX2 is available at runtime on non-Android `x86_64`.
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    {
        settings::current().disable_avx2 == 0 && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    {
        false
    }
}

/// Round nonnegative, bounded samples exactly like f32::round, including
/// the representable value immediately below each half-integer.
#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(crate) fn round_samples(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let whole = _mm256_cvttps_epi32(v);
    let frac = _mm256_sub_ps(v, _mm256_cvtepi32_ps(whole));
    let up = _mm256_cmp_ps(frac, _mm256_set1_ps(0.5), _CMP_GE_OQ);
    _mm256_sub_epi32(whole, _mm256_castps_si256(up))
}

/// Unified compile-time + runtime SIMD dispatch across AVX2, NEON, and scalar fallback.
#[macro_export]
macro_rules! simd_dispatch {
    ($use_avx2:expr; avx2 => $avx2:expr, neon => $neon:expr, fallback => $fallback:expr $(,)?) => {{
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            if $use_avx2 { $avx2 } else { $fallback }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = $use_avx2;
            $neon
        }
        #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
        {
            let _ = $use_avx2;
            $fallback
        }
    }};
    ($use_avx2:expr; avx2 => $avx2:expr, fallback => $fallback:expr $(,)?) => {{
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            if $use_avx2 { $avx2 } else { $fallback }
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
        {
            let _ = $use_avx2;
            $fallback
        }
    }};
    (avx2 => $avx2:expr, neon => $neon:expr, fallback => $fallback:expr $(,)?) => {
        $crate::simd_dispatch!($crate::has_avx2(); avx2 => $avx2, neon => $neon, fallback => $fallback)
    };
    (avx2 => $avx2:expr, fallback => $fallback:expr $(,)?) => {
        $crate::simd_dispatch!($crate::has_avx2(); avx2 => $avx2, fallback => $fallback)
    };
}

/// Return SIMD capability bitmask: bit 0 = AVX2 (`x86_64`), bit 1 = NEON (`aarch64`).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_simd_caps_v1() -> u32 {
    let mut caps = 0u32;
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        caps |= 1;
    }
    #[cfg(target_arch = "aarch64")]
    {
        caps |= 2;
    }
    caps
}

#[cfg(target_arch = "aarch64")]
mod neon;

pub(crate) const LUMA_R: f32 = 0.299;
pub(crate) const LUMA_G: f32 = 0.587;
pub(crate) const LUMA_B: f32 = 0.114;

#[inline(always)]
pub(crate) fn rgb_to_y_bt601(r: f32, g: f32, b: f32) -> f32 {
    LUMA_R * r + LUMA_G * g + LUMA_B * b
}

#[inline(always)]
pub(crate) fn clamp_idx(i: isize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    i.clamp(0, (len - 1) as isize) as usize
}

#[inline(always)]
pub(crate) fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let mut x = i;
    while x < 0 || x >= n {
        if x < 0 {
            x = -x - 1;
        }
        if x >= n {
            x = 2 * n - 1 - x;
        }
    }
    x as usize
}

/// Shared numeric sample conversion trait for `u8`, `u16`, and `f32` image buffers.
pub(crate) trait SampleConvert: Copy + Default + Send + Sync + 'static {
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl SampleConvert for u8 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 255.0) as u8
    }
}

impl SampleConvert for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 65535.0) as u16
    }
}

impl SampleConvert for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
}

#[inline(always)]
pub(crate) fn checked_samples(width: usize, height: usize, channels: usize) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    width.checked_mul(height)?.checked_mul(channels)
}

#[inline(always)]
pub(crate) unsafe fn ffi_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if ptr.is_null() || !ptr.is_aligned() || len > isize::MAX as usize / core::mem::size_of::<T>() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(ptr, len) })
}

#[inline(always)]
pub(crate) unsafe fn ffi_slice_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if ptr.is_null() || !ptr.is_aligned() || len > isize::MAX as usize / core::mem::size_of::<T>() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

// Sort each row, then take the median of the largest minimum,
// the middle median and the smallest maximum. Works lane-wise for SIMD too.
#[inline(always)]
pub(crate) fn median9_by<T: Copy>(
    [a, b, c, d, e, f, g, h, i]: [T; 9],
    min: impl Fn(T, T) -> T,
    max: impl Fn(T, T) -> T,
) -> T {
    let sort3 = |a, b, c| {
        let lo = min(a, b);
        let hi = max(a, b);
        (min(lo, c), max(lo, min(hi, c)), max(hi, c))
    };
    let (a, b, c) = sort3(a, b, c);
    let (d, e, f) = sort3(d, e, f);
    let (g, h, i) = sort3(g, h, i);
    sort3(max(max(a, d), g), sort3(b, e, h).1, min(min(c, f), i)).1
}

#[inline(always)]
pub(crate) fn median9_u16(v: [u16; 9]) -> u16 {
    median9_by(v, u16::min, u16::max)
}

macro_rules! median9_network {
    ($v:expr, $cs:ident) => {{
        $cs(&mut $v, 0, 1); $cs(&mut $v, 3, 4); $cs(&mut $v, 6, 7);
        $cs(&mut $v, 1, 2); $cs(&mut $v, 4, 5); $cs(&mut $v, 7, 8);
        $cs(&mut $v, 0, 1); $cs(&mut $v, 3, 4); $cs(&mut $v, 6, 7);
        $cs(&mut $v, 0, 3); $cs(&mut $v, 3, 6); $cs(&mut $v, 0, 3);
        $cs(&mut $v, 1, 4); $cs(&mut $v, 4, 7); $cs(&mut $v, 1, 4);
        $cs(&mut $v, 2, 5); $cs(&mut $v, 5, 8); $cs(&mut $v, 2, 5);
        $cs(&mut $v, 1, 3); $cs(&mut $v, 5, 7);
        $cs(&mut $v, 2, 6); $cs(&mut $v, 4, 6); $cs(&mut $v, 2, 4);
        $v[4]
    }};
}

#[inline(always)]
pub(crate) fn median9_f32(mut v: [f32; 9]) -> f32 {
    #[inline(always)]
    fn cs(v: &mut [f32; 9], a: usize, b: usize) {
        let lo = v[a].min(v[b]);
        let hi = v[a].max(v[b]);
        v[a] = lo;
        v[b] = hi;
    }
    median9_network!(v, cs)
}

#[cfg(not(target_os = "android"))]
mod settings;
#[cfg(not(target_os = "android"))]
pub use settings::{ProcessingOptions, mars_isp_swap_options_v1};

mod pool;
pub(crate) use pool::{
    parallel_for, parallel_rows_mut, parallel_threads, parallel_zip2_mut, parallel_zip_rows,
};

mod isp;
pub use isp::{
    call_camera_isp_apply_v1, mars_isp_apply_flipped_v1, mars_isp_malvar_finish_u16_v1, mars_isp_still_finish_packed_v1, mars_isp_still_finish_u16_v1,
    mars_isp_still_finish_v1, mars_isp_still_finish_v2, mars_isp_still_finish_v3,
};
#[cfg(not(target_os = "android"))]
pub use isp::{
    mars_isp_absdiff_v1, mars_isp_add_weighted_v1, mars_isp_apply_lut_v1,
    mars_isp_auto_wb_lift_u8_v1, mars_isp_auto_wb_lift_u16_v1, mars_isp_auto_wb_lift_u16_v2, mars_isp_auto_wb_lift_v1,
    mars_isp_auto_wb_lift_v2, mars_isp_auto_wb_lift_v3, mars_isp_autocontrast_v1,
    mars_isp_convert_v1, mars_isp_equalize_v1, mars_isp_flip_rgb_v1, mars_isp_frame_stats_v1,
    mars_isp_frame_stats_v2, mars_isp_histogram_v1, mars_isp_invert_v1,
    mars_isp_median_mad_f32_v1, mars_isp_merge_channels_v1, mars_isp_minmax_v1,
    mars_isp_neutralize_clipped_v1, mars_isp_neutralize_clipped_v2, mars_isp_scale_clamp_v1,
    mars_isp_split_channels_v1, mars_isp_srgb_lut_v1,
    mars_isp_statistics_v1, mars_isp_statistics_v2, StatisticsConfig, StatisticsResult, StatisticsResultV2,
    mars_isp_axis_v1, mars_isp_interp_v1, mars_isp_join_v1, mars_isp_normalize_uint_v1, mars_isp_where_v1,
    mars_isp_color_space_v1, mars_isp_delta_e76_v1,
};

#[cfg(not(target_os = "android"))]
pub use isp::{mars_isp_linear_rgb_v1, mars_isp_quality_v1};
