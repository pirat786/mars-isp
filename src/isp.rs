mod still_finish;
mod stream;

pub use still_finish::{
    mars_isp_malvar_finish_u16_v1, mars_isp_still_finish_packed_v1, mars_isp_still_finish_u16_v1, mars_isp_still_finish_v1, mars_isp_still_finish_v2,
    mars_isp_still_finish_v3,
};
pub use stream::{call_camera_isp_apply_v1, mars_isp_apply_flipped_v1};

#[cfg(not(target_os = "android"))]
mod array;
#[cfg(not(target_os = "android"))]
mod array_ops;
#[cfg(not(target_os = "android"))]
pub use array_ops::{mars_isp_axis_v1, mars_isp_interp_v1, mars_isp_join_v1, mars_isp_normalize_uint_v1, mars_isp_where_v1};
#[cfg(not(target_os = "android"))]
mod statistics;
#[cfg(not(target_os = "android"))]
pub use statistics::{mars_isp_statistics_v1, mars_isp_statistics_v2, StatisticsConfig, StatisticsResult, StatisticsResultV2};
#[cfg(not(target_os = "android"))]
pub(crate) use array::histogram;
#[cfg(not(target_os = "android"))]
mod color;
#[cfg(not(target_os = "android"))]
mod exposure;
#[cfg(not(target_os = "android"))]
mod profiles;
#[cfg(not(target_os = "android"))]
mod bracket;
#[cfg(not(target_os = "android"))]
mod color_space;
#[cfg(not(target_os = "android"))]
pub use color_space::{mars_isp_color_space_v1, mars_isp_delta_e76_v1};
#[cfg(not(target_os = "android"))]
mod pixel;

#[cfg(not(target_os = "android"))]
pub use array::{
    mars_isp_absdiff_v1, mars_isp_add_weighted_v1, mars_isp_apply_lut_v1, mars_isp_histogram_v1,
    mars_isp_median_mad_f32_v1, mars_isp_merge_channels_v1, mars_isp_minmax_v1,
    mars_isp_scale_clamp_v1, mars_isp_split_channels_v1,
};
#[cfg(not(target_os = "android"))]
pub use color::{
    mars_isp_auto_wb_lift_u8_v1, mars_isp_auto_wb_lift_u16_v1, mars_isp_auto_wb_lift_u16_v2, mars_isp_auto_wb_lift_v1,
    mars_isp_auto_wb_lift_v2, mars_isp_auto_wb_lift_v3, mars_isp_flip_rgb_v1,
    mars_isp_frame_stats_v1, mars_isp_frame_stats_v2, mars_isp_neutralize_clipped_v1,
    mars_isp_neutralize_clipped_v2, mars_isp_srgb_lut_v1,
};
#[cfg(not(target_os = "android"))]
pub use pixel::{
    mars_isp_autocontrast_v1, mars_isp_convert_v1, mars_isp_equalize_v1, mars_isp_invert_v1,
};

#[cfg(not(target_os = "android"))]
pub use still_finish::mars_isp_linear_rgb_v1;

#[cfg(not(target_os = "android"))]
mod quality;
#[cfg(not(target_os = "android"))]
pub use quality::mars_isp_quality_v1;
