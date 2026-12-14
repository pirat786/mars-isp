#ifndef CALL_CAMERA_ARAVIS_CAPTURE_H
#define CALL_CAMERA_ARAVIS_CAPTURE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum CallCameraAravisStatus {
    CALL_CAMERA_ARAVIS_OK = 0,
    CALL_CAMERA_ARAVIS_NO_FRAME = 1,
    CALL_CAMERA_ARAVIS_UNAVAILABLE = -1,
    CALL_CAMERA_ARAVIS_BUSY = -2,
    CALL_CAMERA_ARAVIS_INVALID_ARGUMENT = -3,
    CALL_CAMERA_ARAVIS_OPEN_FAILED = -4,
    CALL_CAMERA_ARAVIS_ACQUISITION_FAILED = -5,
    CALL_CAMERA_ARAVIS_RESTORE_FAILED = -6,
    CALL_CAMERA_ARAVIS_UNSUPPORTED_FRAME = -7
};

/* Copy the nullable strings before returning from the visitor. */
typedef void (*CallCameraDeviceVisitor)(
    const char *id, const char *protocol, const char *serial, void *context);
int call_camera_aravis_discover_v1(CallCameraDeviceVisitor visitor, void *context);

/* The raw buffer is valid only while the visitor is running. */
typedef void (*CallCameraFrameVisitor)(
    const uint8_t *data, size_t size, int width, int height,
    unsigned int pixel_format, void *context);
int call_camera_aravis_capture_v1(
    const char *id, uint64_t timeout_us, CallCameraFrameVisitor visitor, void *context);

/* The destination must have room for width * height bytes.
 * The Aravis objects are borrowed for the duration of the call.
 * read_bayer8 returns the newest available frame and requeues
 * every ArvBuffer it pops. On success, wait_ns measures waiting
 * and draining the ArvStream, before copying the Bayer pixels. */
int call_camera_aravis_copy_bayer8_v1(void *arv_buffer, uint8_t *dst, int width, int height);
int call_camera_aravis_read_bayer8_v1(
    void *arv_stream, uint64_t timeout_us, uint8_t *dst, int width, int height, uint64_t *wait_ns);

/* --- RGB8 ISP, Bayer demosaic, packed Mono10/Bayer10 unpack, TurboJPEG --- */
void call_camera_isp_apply_v1(
    const uint8_t *src, uint8_t *dst, size_t pixels,
    const int16_t matrix[9], const uint8_t wb[3][256], const uint8_t tone[256]);

int mars_isp_apply_flipped_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    int hflip, int vflip, const int16_t matrix[9], const uint8_t wb[3][256],
    const uint8_t tone[256]);

/* Matching packed images, sample_bytes 1/2/4 for uint8/uint16/float32.
 * Modes 0 MSE, 1 PSNR, 2 mean valid 7x7 SSIM write one double.
 * Mode 3 compares aligned gray or RGB strips and writes four doubles:
 * bias (b-a), MAE, RMSE, gradient MAE. Output must be separate. */
int mars_isp_quality_v1(
    const uint8_t *a, const uint8_t *b, size_t width, size_t height,
    size_t channels, size_t sample_bytes, double data_range, uint32_t mode, double *out);

/* Packed linear RGB, sample_bytes = 1 (u8), 2 (u16), 4 (f32).
 * Separate float output in input units, no LUT. Returns -2 for nonfinite input. */
int mars_isp_linear_rgb_v1(
    const uint8_t *src, float *dst, size_t width, size_t height, size_t sample_bytes,
    const float gains[3], const float matrix[9], float exposure, float white_level,
    float highlight_threshold, uint32_t use_ccm);

int mars_isp_still_finish_v1(
    const float *src, uint8_t *dst, size_t pixels,
    const float gains[3], const float matrix[9], int use_ccm,
    float lift, float white_level, const uint8_t *lut, size_t lut_len,
    size_t out_bytes);

int mars_isp_still_finish_v2(
    const float *src, uint8_t *dst, size_t pixels,
    const float gains[3], const float matrix[9], int use_ccm,
    float lift, float white_level, float highlight_threshold,
    const uint8_t *lut, size_t lut_len, size_t out_bytes);

/* pattern: 0=RGGB, 1=BGGR, 2=GRBG, 3=GBRG; sample_bytes: 1 or 2. */
int mars_isp_demosaic_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t pattern, size_t sample_bytes);

int mars_isp_demosaic_malvar_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t pattern, size_t sample_bytes);

int mars_isp_demosaic_rcd_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t pattern, size_t sample_bytes);

int mars_isp_demosaic_ahd_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t pattern, size_t sample_bytes);

int mars_isp_defringe_v1(
    uint8_t *rgb, size_t width, size_t height, float strength, size_t sample_bytes);

int mars_isp_denoise_chroma_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t strength, size_t sample_bytes);

int mars_isp_denoise_chroma_v2(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t strength, int gray_floor, size_t sample_bytes);

int mars_isp_radial_shade_v1(
    uint8_t *rgb, size_t width, size_t height,
    float cx, float cy, float edge, float start, float slope, float ref_r, float boost,
    size_t sample_bytes);

int mars_isp_mask_ring_v1(
    uint8_t *rgb, size_t width, size_t height,
    float cx, float cy, float core_mask, float rim_mask,
    size_t sample_bytes);

uint32_t mars_isp_abi_version(void);

int mars_isp_still_finish_v3(
    const float *src, uint8_t *dst, size_t width, size_t height,
    const float gains[3], const float matrix[9], int use_ccm,
    float lift, float white_level, float highlight_threshold,
    const float shade_params[7],
    const uint8_t *lut, size_t lut_len, size_t out_bytes);

int mars_isp_hotpix_cfa_v1(
    uint8_t *raw, size_t width, size_t height, float sigma, size_t sample_bytes);

int mars_isp_denoise_bayer_v1(
    uint8_t *raw, size_t width, size_t height, float strength, float white_level, size_t sample_bytes);

int mars_isp_sharpen_y_v1(
    uint8_t *rgb, size_t width, size_t height, float amount, float spike_thresh, size_t sample_bytes);

/* v2 filters use full-width strips. Zero selects full height or unlimited scratch.
 * Return -2 if the buffer budget cannot accommodate a strip with its halo.
 * Radius in CFA samples (1..8) or RGB pixels (1..64). Threshold in [0,1]. */
int mars_isp_denoise_bayer_v2(
    uint8_t *raw, size_t width, size_t height, float strength, float white_level,
    size_t sample_bytes, size_t radius, size_t tile_rows, size_t scratch_bytes);
int mars_isp_sharpen_y_v2(
    uint8_t *rgb, size_t width, size_t height, float amount, float spike_thresh,
    size_t sample_bytes, size_t radius, float threshold, size_t tile_rows, size_t scratch_bytes);

int mars_isp_lsc_mesh_v1(
    uint8_t *buf, size_t width, size_t height,
    const float *mesh, size_t mesh_w, size_t mesh_h, size_t channels, size_t sample_bytes);

int mars_isp_srgb_lut_v1(
    uint8_t *lut, size_t len, float gamma, float shoulder, size_t sample_bytes);

int mars_isp_bayer_cells_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t pattern, size_t cell_step, size_t sample_bytes);

int mars_isp_dpc_v1(
    const float *src, float *dst, size_t width, size_t height,
    float white_level, float abs_thr_10bit, float rel_thr,
    const int32_t *defect_ys, const int32_t *defect_xs, size_t defect_count,
    size_t *out_fixed);

/* Packed rows, stride in bytes. MIPI requires whole groups. LSB rows may end mid-byte.
   Output is width * height native uint16_t values. Return 0 on success, -1 on invalid input. */
enum MarsIspRawPacking {
    MARS_ISP_MIPI10 = 10, MARS_ISP_MIPI12 = 12, MARS_ISP_MIPI14 = 14,
    MARS_ISP_RAW12_LE = 112, MARS_ISP_RAW14_LE = 114
};
int mars_isp_unpack_raw_v1(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t dst_samples,
    size_t width, size_t height, size_t stride, uint32_t format);

int mars_isp_unpack_mono10_v1(
    const uint8_t *src, uint16_t *dst, size_t width, size_t height, size_t stride);

typedef void (*MarsIspJpegVisitor)(const uint8_t *data, size_t size, void *context);
int mars_isp_encode_jpeg_v1(
    const uint8_t *src, int width, int height, int quality,
    int bgr, int full_chroma, MarsIspJpegVisitor visitor, void *context);

/* --- Owned Aravis camera and stream session API --- */
typedef struct MarsAravisFrameInfo {
    void *buffer;
    const uint8_t *data;
    size_t size;
    int width;
    int height;
    int padding;
    int status;
    unsigned int pixel_format;
} MarsAravisFrameInfo;

typedef struct MarsAravisControls {
    const char *exposure_mode;
    const char *test_image;
    double values[7]; /* shutter, gain, brightness, contrast, saturation, sharpness, ev */
} MarsAravisControls;

typedef struct MarsAravisFrameFormat {
    char name[64];
    uint8_t kind;    /* 0=RGGB, 1=BGGR, 2=GRBG, 3=GBRG, 4=RGB8, 5=BGR8 */
    uint8_t bits;    /* 8 or 10 */
    uint8_t packing; /* 0=8-bit, 1=16-bit, 2=packed10 */
} MarsAravisFrameFormat;

int mars_aravis_open_v1(const char *id, void **out_camera);
void mars_aravis_unref_v1(void *object);
int mars_aravis_start_v1(void *camera);
int mars_aravis_stop_v1(void *camera);
int mars_aravis_software_trigger_v1(void *camera);
int mars_aravis_set_float_v1(void *camera, const char *feature, double value);
int mars_aravis_get_float_v1(void *camera, const char *feature, double *out);
int mars_aravis_set_integer_v1(void *camera, const char *feature, int64_t value);
int mars_aravis_get_integer_v1(void *camera, const char *feature, int64_t *out);
int mars_aravis_set_boolean_v1(void *camera, const char *feature, int value);
int mars_aravis_get_boolean_v1(void *camera, const char *feature, int *out);
int mars_aravis_set_string_v1(void *camera, const char *feature, const char *value);
int mars_aravis_get_string_v1(void *camera, const char *feature, const char **out);
int mars_aravis_execute_v1(void *camera, const char *name);
int mars_aravis_set_region_v1(void *camera, int x, int y, int w, int h);
int mars_aravis_region_v1(void *camera, int out[4]);
int mars_aravis_set_binning_v1(void *camera, int x, int y);
int mars_aravis_sensor_size_v1(void *camera, int out[2]);
int mars_aravis_width_bounds_v1(void *camera, int out[2]);
int mars_aravis_height_bounds_v1(void *camera, int out[2]);
int mars_aravis_integer_increment_v1(void *camera, const char *name, int64_t *out);
int mars_aravis_configure_trigger_v1(void *camera, int enable);
int mars_aravis_apply_controls_v1(void *camera, const MarsAravisControls *controls);
int mars_aravis_pick_format_v1(void *camera, int prefer_10bit, MarsAravisFrameFormat *result);
int mars_aravis_apply_roi_v1(void *camera, const double roi[4], int out[4]);
int mars_aravis_stream_v1(void *camera, unsigned int count, void **out_stream);
int mars_aravis_pop_v1(void *stream, uint64_t timeout_us, int latest, MarsAravisFrameInfo *out);
void mars_aravis_requeue_v1(void *stream, void *buffer);

typedef struct MarsAravisControlsV2 {
    const char *exposure_mode;
    const char *test_image;
    double values[7];
    int8_t reverse_x;
    int8_t reverse_y;
} MarsAravisControlsV2;

int mars_aravis_apply_controls_v2(void *camera, const MarsAravisControlsV2 *controls);
int mars_aravis_pick_format_v2(void *camera, int prefer_bits, MarsAravisFrameFormat *result);

/* --- Threading & SIMD --- */
size_t mars_isp_set_num_threads_v1(size_t n);
size_t mars_isp_get_num_threads_v1(void);
uint32_t mars_isp_simd_caps_v1(void);

/* --- Extended RAW, Color, Post, Geometry & Codecs --- */
typedef struct MarsIspDefringeConfig {
    float contrast_lo;
    float contrast_hi;
    float bright_lo;
    float bright_span;
    float sobel_gain;
    float sat_base;
    float sat_span;
    float desat_factor;
} MarsIspDefringeConfig;

typedef struct MarsIspChromaDenoiseConfig {
    int32_t gray_floor;
    float gray_y_lo;
    float gray_y_span;
} MarsIspChromaDenoiseConfig;

typedef struct MarsIspAutoWbConfig {
    float ring_lo;
    float ring_hi;
    float chroma_max;
    float target_med;
    float min_luma;
    float percentile_hi;
    float gain_min;
    float gain_max;
    float lift_max;
    float lift_deadband;
    int32_t step;
} MarsIspAutoWbConfig;

int mars_isp_dpc_u16_to_f32_v1(
    const uint16_t *src, float *dst, size_t width, size_t height,
    float white_level, float abs_thr_10bit, float rel_thr,
    const int32_t *defect_ys, const int32_t *defect_xs, size_t defect_count,
    size_t *out_fixed);
int mars_isp_dpc_u8_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    float white_level, float abs_thr_10bit, float rel_thr,
    const int32_t *defect_ys, const int32_t *defect_xs, size_t defect_count,
    size_t *out_fixed);
int mars_isp_dpc_u16_v1(
    const uint16_t *src, uint16_t *dst, size_t width, size_t height,
    float white_level, float abs_thr_10bit, float rel_thr,
    const int32_t *defect_ys, const int32_t *defect_xs, size_t defect_count,
    size_t *out_fixed);
int mars_isp_black_level_v1(
    uint8_t *buf, size_t width, size_t height,
    float black_pct, float white_level, size_t sample_bytes);
int mars_isp_stack_accum_u16_v1(
    const uint16_t *plane, float *sum, uint16_t *mn, uint16_t *mx, size_t len);
int mars_isp_estimate_cfa_black_v1(
    const uint8_t *raw, size_t w, size_t h, uint32_t dtype_code, uint32_t pattern,
    float white_level, float max_dn8, float skip_dn8, float *out_levels);

int mars_isp_bayer8_stream_v1(
    const uint8_t *bayer, uint8_t *dst, size_t width, size_t height,
    size_t pattern, int32_t hflip, int32_t vflip,
    const int16_t matrix[9], const uint8_t wb[3][256], const uint8_t tone[256]);
/* Grid stores ceil(width/step)*ceil(height/step) RGB16 pixels. */
int mars_isp_malvar_grid_u16_v1(const uint16_t *raw, uint16_t *grid,
    size_t width, size_t height, size_t pattern, size_t step);
/* neutralize: 0 off, 1 fractional, 2 round to uint16 before shading. */
int mars_isp_malvar_finish_u16_v1(
    const uint16_t *raw, uint8_t *dst, size_t width, size_t height,
    const float gains[3], const float matrix[9], int32_t use_ccm,
    float lift, float white_level, float highlight_threshold,
    const float shade_params[7], const uint8_t *lut, size_t lut_len, size_t out_bytes,
    size_t pattern, int32_t neutralize, float green_frac);
/* Optional configs follow chroma denoise v3 and defringe v2. RGB8 only. */
int mars_isp_chroma_defringe_inplace_v1(
    uint8_t *dst, size_t width, size_t height, size_t strength_nr,
    const void *nr_cfg, float strength_df, const void *df_cfg);
int mars_isp_still_finish_packed_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    const float gains[3], const float matrix[9], int32_t use_ccm,
    float lift, float white_level, float highlight_threshold,
    const float shade_params[7], const uint8_t *lut, size_t lut_len, size_t out_bytes,
    size_t in_bytes, int32_t neutralize, float green_frac);
int mars_isp_still_finish_u16_v1(
    const uint16_t *src, uint8_t *dst, size_t width, size_t height,
    const float gains[3], const float matrix[9], int32_t use_ccm,
    float lift, float white_level, float highlight_threshold,
    const float shade_params[7], const uint8_t *lut, size_t lut_len, size_t out_bytes);

int mars_isp_flip_rgb_inplace_v1(
    uint8_t *data, size_t width, size_t height,
    int32_t hflip, int32_t vflip, size_t sample_bytes);
int mars_isp_flip_rgb_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    int32_t hflip, int32_t vflip, size_t sample_bytes);
/* All outputs must be writable and disjoint from the inputs.
   Use native-endian contiguous buffers. Functions return 0 on success or -1 on invalid input. */
int mars_isp_temperature_profile_v1(
    const float *low_plane, const float *high_plane, float *dst, size_t samples,
    double low_c, double high_c, double temperature_c);
/* RGB8/16/F32. params = red dx,dy,scale, blue dx,dy,scale, center x,y. */
int mars_isp_correct_chromatic_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t sample_bytes, const float params[8]);
/* Each patch is measured RGB followed by target RGB in linear units. */
int mars_isp_fit_ccm_v1(const double *patches, size_t count, double matrix[9]);
enum MarsIspBracketMode {
    MARS_ISP_MERGE_HDR = 0, MARS_ISP_EXPOSURE_FUSION = 1, MARS_ISP_TEMPORAL_RAW = 2
};
/* Modes 0/1 use count positive exposure times and float32 output (1 or 3 channels).
   Mode 2 uses one integer channel, times may be NULL, and output matches the input type.
   reference is zero-based. Threshold is normalized for modes 0/1 and in DN for mode 2. */
int mars_isp_bracket_v1(
    const uint8_t *const *frames, size_t count, size_t pixels, size_t channels, size_t sample_bytes,
    const double *times, size_t reference, double white, double threshold, uint32_t mode, uint8_t *dst);
int mars_isp_local_tone_map_v1(
    const float *src, float *dst, size_t width, size_t height, float sigma, float shadows, float shoulder);

/* Calibrate Bayer samples. dark and flat are nullable float32 planes in sensor units.
   The output is disjoint, aligned and has the same dtype and dimensions as the input. */
int mars_isp_calibrate_raw_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height, size_t sample_bytes,
    const float *dark, const float *flat, size_t pattern, uint32_t white_level,
    double max_gain, int32_t equalize_green);

/* RAW exposure suggestion only. roi = x,y,w,h. params = current_us,min_us,max_us,
   white_level,target,clip_frac,max_clipped,max_step_ev. Fractions use 0..1.
   result = next_us,delta_ev,roi_mean/white_level,full_frame_clipped_fraction. */
int mars_isp_recommend_exposure_v1(
    const uint8_t *src, size_t width, size_t height, size_t sample_bytes,
    const size_t roi[4], const double params[8], double result[4]);
int mars_isp_frame_stats_v1(
    const uint8_t *buf, size_t width, size_t height, size_t channels,
    size_t sample_bytes, float white_level, float out_stats[5]);
int mars_isp_frame_stats_v2(
    const uint8_t *buf, size_t width, size_t height, size_t channels,
    size_t sample_bytes, float white_level, float clip_frac, size_t step_in,
    float out_stats[5]);
int mars_isp_auto_wb_lift_v1(
    const float *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    float in_out_gains[3], float *out_lift);
int mars_isp_auto_wb_lift_v2(
    const float *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    float ring_lo, float ring_hi, float chroma_max, float target_med,
    float in_out_gains[3], float *out_lift);
int mars_isp_auto_wb_lift_v3(
    const float *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    const MarsIspAutoWbConfig *cfg, float in_out_gains[3], float *out_lift);
int mars_isp_auto_wb_lift_u16_v1(
    const uint16_t *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    float ring_lo, float ring_hi, float chroma_max, float target_med,
    float in_out_gains[3], float *out_lift);
int mars_isp_auto_wb_lift_u8_v1(
    const uint8_t *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    const MarsIspAutoWbConfig *cfg, float in_out_gains[3], float *out_lift);
int mars_isp_auto_wb_lift_u16_v2(
    const uint16_t *rgb, size_t width, size_t height, const float matrix[9],
    int32_t use_ccm, float white_level, int32_t compute_wb,
    const MarsIspAutoWbConfig *cfg, float in_out_gains[3], float *out_lift);
int mars_isp_neutralize_clipped_v1(
    uint8_t *rgb, size_t width, size_t height, float white_level,
    const float gains[3], size_t sample_bytes);
int mars_isp_neutralize_clipped_v2(
    uint8_t *rgb, size_t width, size_t height, float white_level,
    const float gains[3], float green_frac, size_t sample_bytes);

int mars_isp_defringe_v2(
    uint8_t *rgb, size_t width, size_t height, float strength,
    const MarsIspDefringeConfig *cfg, size_t sample_bytes);
int mars_isp_denoise_chroma_v3(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t strength, const MarsIspChromaDenoiseConfig *cfg, size_t sample_bytes);

int mars_isp_gaussian_blur_v1(
    const uint8_t *src, uint8_t *dst, uint32_t width, uint32_t height,
    uint32_t channels, float sigma, uint32_t sample_bytes);
int mars_isp_sobel_v1(
    const uint8_t *src, float *dst_gx, float *dst_gy,
    uint32_t width, uint32_t height, uint32_t sample_bytes);
int mars_isp_richardson_lucy_v1(
    const float *src, float *dst, uint32_t width, uint32_t height,
    float sigma, uint32_t iterations);
int mars_isp_morph_v1(
    const uint8_t *src, uint8_t *dst, uint32_t width, uint32_t height,
    uint32_t ksize, int32_t op, uint32_t sample_bytes);
int mars_isp_noise_sigma_v1(
    const uint8_t *src, uint32_t width, uint32_t height,
    uint32_t channels, uint32_t sample_bytes, float *out_sigma);
int mars_isp_temporal_denoise_bgra_v1(
    const uint8_t *cur, const uint8_t *prev, uint8_t *out,
    size_t w, size_t h, float alpha, uint8_t motion_threshold);

int mars_isp_fisheye_maps_v1(
    size_t out_w, size_t out_h, size_t x0, size_t x1, size_t y0, size_t y1,
    float cx, float cy, float radius, int32_t proj_id, float fov_deg, float theta_min_deg,
    float *map_x, float *map_y, float *dx_out, float *dy_out);
int mars_isp_polar_maps_v1(
    float cx, float cy, const float *rho_values, size_t n_rows, size_t n_cols,
    float *map_x, float *map_y);
int mars_isp_resize_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst, size_t dw, size_t dh,
    size_t channels, size_t sample_bytes, int32_t mode);
int mars_isp_align_sad_v1(
    const uint8_t *a, size_t aw, size_t ah, const uint8_t *b, size_t bw, size_t bh,
    size_t channels, size_t min_overlap_x, size_t max_overlap_x, int32_t max_dy,
    size_t stride_step, int32_t *out_dx, int32_t *out_dy, float *out_conf);
int mars_isp_blend_feather_v1(
    const uint8_t *left, size_t lw, size_t lh, const uint8_t *right, size_t rw, size_t rh,
    uint8_t *dst, size_t dw, size_t dh, size_t dx, int32_t dy,
    size_t channels, int32_t cosine);
int mars_isp_remap_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst, size_t dw, size_t dh,
    const float *map_x, const float *map_y, size_t channels, size_t sample_bytes,
    int32_t interp, int32_t border_mode, uint16_t border_val);
int mars_isp_polar_unwrap_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst, size_t ow, size_t oh,
    float cx, float cy, float r_inner, float r_outer, float start_angle_rad, float sweep_rad,
    size_t channels, size_t sample_bytes, int32_t interp, uint16_t border_val);
int mars_isp_rotate_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst, size_t dw, size_t dh,
    float angle_deg, float cx, float cy, float scale,
    size_t channels, size_t sample_bytes, uint16_t border_val);
int mars_isp_rotate90_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, int32_t k);
int mars_isp_flip_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, int32_t hflip, int32_t vflip);
int mars_isp_transpose_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, int32_t transverse);
int mars_isp_crop_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst,
    size_t x0, size_t y0, size_t cw, size_t ch_h,
    size_t channels, size_t sample_bytes);
int mars_isp_pad_v1(
    const uint8_t *src, size_t sw, size_t sh, uint8_t *dst,
    size_t top, size_t bottom, size_t left, size_t right,
    size_t channels, size_t sample_bytes, int32_t border_mode, float border_val);

int mars_isp_convert_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, int32_t mode);
int mars_isp_invert_v1(
    const uint8_t *src, uint8_t *dst, size_t len, size_t sample_bytes);
int mars_isp_autocontrast_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, float cutoff_lo, float cutoff_hi);
int mars_isp_equalize_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes);

int mars_isp_absdiff_v1(
    const uint8_t *a, const uint8_t *b, uint8_t *dst, size_t len, size_t sample_bytes);
int mars_isp_add_weighted_v1(
    const uint8_t *a, const uint8_t *b, uint8_t *dst, size_t len,
    float alpha, float beta, float gamma, size_t sample_bytes);
int mars_isp_scale_clamp_v1(
    const uint8_t *src, uint8_t *dst, size_t len,
    float gain, float bias, float lo, float hi, size_t src_bytes, size_t dst_bytes);
int mars_isp_apply_lut_v1(
    const uint8_t *src, uint8_t *dst, size_t len,
    const uint8_t *lut, size_t lut_len, size_t src_bytes, size_t dst_bytes);
int mars_isp_median_mad_f32_v1(
    const float *src, size_t len, float *out_med, float *out_mad);
int mars_isp_split_channels_v1(
    const uint8_t *src, uint8_t *const *planes, size_t pixels, size_t channels, size_t sample_bytes);
int mars_isp_merge_channels_v1(
    const uint8_t *const *planes, uint8_t *dst, size_t pixels, size_t channels, size_t sample_bytes);
int mars_isp_minmax_v1(
    const uint8_t *src, size_t len, size_t sample_bytes, double *out_min, double *out_max);
int mars_isp_histogram_v1(
    const uint8_t *src, size_t len, size_t sample_bytes, uint32_t *out_bins, size_t n_bins);

typedef struct {
    size_t width, height, channels, sample_bytes;
    size_t x, y, roi_width, roi_height, per_channel, ddof;
} MarsIspStatisticsConfig;
typedef struct {
    uint64_t count, nonzero, sum, min, max;
    double mean, variance, stddev;
} MarsIspStatisticsResult;
/* Packed native U8/U16, 1..4 channels. Optional full-size U8 mask (nonzero selects).
 * groups = per_channel ? channels : 1. Caller supplies groups results, groups*nq
 * doubles in channel-major order, and optionally groups*(256 or 65536) bins.
 * q in [0,100], linear interpolation. -1 invalid, -2 count <= ddof. */
int mars_isp_statistics_v1(
    const uint8_t *src, const uint8_t *mask, const MarsIspStatisticsConfig *config,
    const double *q, size_t nq, MarsIspStatisticsResult *results, double *values, uint64_t *bins);

enum MarsIspStatsField {
    MARS_STATS_COUNT = 1, MARS_STATS_NONZERO = 2, MARS_STATS_SUM = 4,
    MARS_STATS_MIN = 8, MARS_STATS_MAX = 16, MARS_STATS_MEAN = 32,
    MARS_STATS_VAR = 64, MARS_STATS_STD = 128, MARS_STATS_DEFAULT = 255,
    MARS_STATS_ARGMIN = 256, MARS_STATS_ARGMAX = 512
};
typedef struct {
    uint64_t count, nonzero, integer_sum, argmin, argmax;
    double sum, min, max, mean, variance, stddev;
} MarsIspStatisticsResultV2;
/* Same buffers as v1. sample_bytes=4 selects F32 (bins must be NULL).
 * Read only requested fields. Use integer_sum for exact U8/U16 sums.
 * Indices are first flat offsets in the original image, pixel offsets per channel.
 * omit_nonfinite: 0 returns -3 on selected NaN/Inf, 1 skips these samples.
 * ddof applies only to variance/stddev. Empty selections return -2. */
int mars_isp_statistics_v2(
    const uint8_t *src, const uint8_t *mask, const MarsIspStatisticsConfig *config,
    uint32_t fields, uint32_t omit_nonfinite, const double *q, size_t nq,
    MarsIspStatisticsResultV2 *results, double *values, uint64_t *bins);

/* Packed U8/U16/F32 arrays (sample_bytes 1/2/4). Inputs and output disjoint.
 * src shape [outer, n, inner]. 0: diff (n-1), 1: prefix sum (U64 for
 * integers, F32 for F32), 2: roll toward larger indices by shift < n. */
int mars_isp_axis_v1(const uint8_t *src, uint8_t *dst, size_t outer, size_t n,
    size_t inner, size_t sample_bytes, uint32_t op, size_t shift);
/* U8/U16 only. Constants map to lo. Round ties upward. */
int mars_isp_normalize_uint_v1(const uint8_t *src, uint8_t *dst, size_t len,
    size_t sample_bytes, uint32_t lo, uint32_t hi);
/* One mask byte per repeat samples (1..4). Bits 0 and 1 mark scalar x and y. */
int mars_isp_where_v1(const uint8_t *mask, const uint8_t *x, const uint8_t *y,
    uint8_t *dst, size_t len, size_t repeat, size_t sample_bytes, uint32_t scalars);
/* n strictly increasing knots and n values. Constant extension at both ends. */
int mars_isp_interp_v1(const uint8_t *src, float *dst, size_t len, size_t sample_bytes,
    const double *xp, const double *fp, size_t n);
/* Each input spans rows * sizes[i] bytes. Output spans rows * sum(sizes). */
int mars_isp_join_v1(const uint8_t *const *src, const size_t *sizes, size_t count,
    size_t rows, uint8_t *dst);

enum MarsIspColorSpace {
    MARS_RGB_TO_XYZ = 0, MARS_XYZ_TO_RGB = 1,
    MARS_RGB_TO_YUV = 2, MARS_YUV_TO_RGB = 3,
    MARS_RGB_TO_LAB = 4, MARS_LAB_TO_RGB = 5
};
/* Packed triples, separate output. RGB is encoded sRGB U8/U16 or normalized
 * F32. Other spaces use F32: D65 XYZ (white Y=1), Lab D65, full-range YUV
 * with signed U,V. -1 invalid arguments, -2 nonfinite input (discard output). */
int mars_isp_color_space_v1(const uint8_t *src, uint8_t *dst, size_t pixels,
    size_t src_bytes, size_t dst_bytes, uint32_t mode);
/* CIE76 distance between two Lab triples per pixel, one F32 result per pixel. */
int mars_isp_delta_e76_v1(const float *left, const float *right, float *dst, size_t pixels);

int mars_isp_clahe_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, float clip_limit, size_t grid_x, size_t grid_y);
int mars_isp_median_blur_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, size_t ksize);
int mars_isp_threshold_v1(
    const uint8_t *src, uint8_t *dst, size_t len, size_t sample_bytes,
    float thresh, float maxval, int32_t mode, float *out_thresh);
int mars_isp_in_range_v1(
    const uint8_t *src, uint8_t *dst, size_t pixels, size_t channels,
    size_t sample_bytes, const float *lower, const float *upper);
int mars_isp_copy_masked_v1(
    const uint8_t *src, const uint8_t *mask, uint8_t *dst,
    size_t pixels, size_t channels, size_t sample_bytes);
int mars_isp_laplacian_v1(
    const uint8_t *src, float *dst, size_t width, size_t height,
    size_t sample_bytes, double *out_var);
int mars_isp_filter2d_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height,
    size_t channels, size_t sample_bytes, const float *kernel, size_t kw, size_t kh);
int mars_isp_integral_v1(
    const uint8_t *src, uint8_t *dst, size_t width, size_t height, size_t sample_bytes);
/* Packed gray or RGB, >=8x8, sample_bytes 1/2/4 for uint8/uint16/float32.
 * window: 0 rectangular, 1 Hann. Output: reference-to-moving dx, dy, peak gap. */
int mars_isp_phase_correlate_v1(
    const uint8_t *reference, const uint8_t *moving, size_t width, size_t height,
    size_t channels, size_t sample_bytes, uint32_t window, double out[3]);
int mars_isp_match_template_v1(
    const uint8_t *img, size_t iw, size_t ih,
    const uint8_t *templ, size_t tw, size_t th,
    size_t channels, size_t sample_bytes, float *dst, int32_t method);

typedef void (*MarsIspImageDecodeVisitor)(
    const uint8_t *data, size_t len, size_t width, size_t height,
    size_t channels, size_t sample_bytes, void *context);
/* Signature-based still image API. Zero means success, -1 invalid image, -2 output
   limit exceeded, -3 disabled Cargo feature, -4 write error. Pages are zero-based. */
enum MarsImageKind {
    MARS_PNG = 1, MARS_JPEG = 2, MARS_TIFF = 3, MARS_BIGTIFF = 4,
    MARS_WEBP = 5, MARS_PGM = 6, MARS_PPM = 7, MARS_BMP = 8
};
typedef struct {
    const uint8_t *data;
    uint32_t width, height, channels, sample_bytes;
} MarsImagePage;
/* info = format, width, height, channels, sample_bytes, has_next.
   A NULL visitor requests only the header. Decoded pixels are valid during the callback. */
int mars_isp_read_image_v1(
    const uint8_t *data, size_t len, size_t page, size_t max_bytes, size_t info[6],
    MarsIspImageDecodeVisitor visitor, void *context);
/* For TIFF/BigTIFF, WebP, PGM/PPM and BMP. Pass an existing staging path
   (UTF-8, NUL-terminated, truncated on open) or NULL to receive encoded bytes. */
int mars_isp_write_image_v1(
    const MarsImagePage *pages, size_t count, size_t format, uint32_t rows_per_strip,
    const char *path, MarsIspJpegVisitor visitor, void *context);

typedef struct {
    const uint8_t *data;
    size_t length, stride;
} MarsCameraPlane;
enum MarsCameraLayout {
    MARS_NV12 = 0, MARS_NV21 = 1, MARS_I420 = 2, MARS_YV12 = 3, MARS_YUYV = 4,
    MARS_UYVY = 5, MARS_RGB565_LE = 6, MARS_RGB565_BE = 7
};
/* flags: 1 full range, 2 BT.709, 4 BGR. Output covers width*height*3
   disjoint writable bytes. For MJPEG use mars_isp_decode_jpeg_v1 per frame. */
int mars_isp_camera_rgb_v1(
    const MarsCameraPlane *planes, size_t count, uint8_t *dst, size_t width, size_t height,
    uint32_t format, uint32_t flags);

int mars_isp_decode_png_v1(
    const uint8_t *data, size_t len, MarsIspImageDecodeVisitor visitor, void *context);
int mars_isp_decode_jpeg_v1(
    const uint8_t *data, size_t len, MarsIspImageDecodeVisitor visitor, void *context);

int mars_isp_encode_jpeg_v2(
    const uint8_t *src, int width, int height, int quality,
    int bgr, int full_chroma, uint16_t dpi_x, uint16_t dpi_y,
    MarsIspJpegVisitor visitor, void *context);
int mars_isp_save_jpeg_v1(
    const uint8_t *path_utf8, size_t path_len, const uint8_t *src,
    int width, int height, int quality, int bgr, int full_chroma,
    uint16_t dpi_x, uint16_t dpi_y);
int mars_isp_encode_png_v1(
    const uint8_t *rgb, size_t width, size_t height, size_t sample_bytes,
    int level, MarsIspJpegVisitor visitor, void *context);
int mars_isp_encode_png_v2(
    const uint8_t *src, size_t width, size_t height, size_t channels,
    size_t sample_bytes, int level, uint32_t ppm_x, uint32_t ppm_y,
    MarsIspJpegVisitor visitor, void *context);
int mars_isp_save_png_v1(
    const uint8_t *path_utf8, size_t path_len, const uint8_t *src,
    size_t width, size_t height, size_t channels, size_t sample_bytes,
    int level, uint32_t ppm_x, uint32_t ppm_y);
int mars_isp_encode_png16_gray_v1(
    const uint16_t *raw, size_t width, size_t height,
    int level, MarsIspJpegVisitor visitor, void *context);
int mars_isp_compress_strip_bgr_v1(
    const uint8_t *bgr, size_t width, size_t height, int level,
    uint32_t adler_in, uint32_t *adler_out, MarsIspJpegVisitor visitor, void *context);

/* --- Stitching API --- */
typedef struct MarsStitchFrame {
    const uint8_t *data;
    size_t width;
    size_t height;
    size_t stride;
    uint32_t format;
} MarsStitchFrame;

typedef struct MarsStitchResult {
    uint8_t *data;
    size_t len;
    size_t width;
    size_t height;
    uint32_t format;
    int32_t status;
} MarsStitchResult;

typedef struct MarsStitchAlignment {
    ptrdiff_t dx;
    ptrdiff_t dy;
    float confidence;
    int32_t status;
} MarsStitchAlignment;

typedef struct MarsStitchConfig {
    int32_t curve;
    ptrdiff_t blend_width;
    ptrdiff_t low_band_width;
    int32_t axis;
    int32_t gain_match;
    int32_t gain_mode;
    float gain_clamp_min;
    float gain_clamp_max;
} MarsStitchConfig;

void mars_isp_stitch_free_v1(uint8_t *ptr, size_t len);
MarsStitchResult mars_isp_stitch_fixed_v1(
    const MarsStitchFrame *frames, size_t frame_count,
    ptrdiff_t dx, ptrdiff_t dy, const MarsStitchConfig *cfg_ptr);
int32_t mars_isp_stitch_fixed_to_png_v1(
    const MarsStitchFrame *frames, size_t frame_count, const char *out_path,
    ptrdiff_t dx, ptrdiff_t dy, const MarsStitchConfig *cfg_ptr,
    size_t *out_w, size_t *out_h, size_t *out_ch);
int32_t mars_isp_stitch_fixed_to_raw_v1(
    const MarsStitchFrame *frames, size_t frame_count, const char *out_path,
    ptrdiff_t dx, ptrdiff_t dy, const MarsStitchConfig *cfg_ptr,
    size_t *out_w, size_t *out_h, size_t *out_ch);
MarsStitchResult mars_isp_stitch_sad_v1(
    const MarsStitchFrame *frames, size_t frame_count,
    size_t min_overlap_x, size_t max_overlap_x, ptrdiff_t max_dy,
    size_t stride_step, int32_t metric, float roi_margin, int32_t coarse_to_fine,
    float min_confidence, const MarsStitchConfig *cfg_ptr,
    MarsStitchAlignment *out_alignments, size_t out_alignments_cap);
/* Thread-local processing options. Exchange twice on the same thread to restore. */
typedef struct {
    uint32_t threads, disable_avx2, block_size, levels, coarse_size, radius;
    uint32_t phase_enabled, window, band_divisor, grid, guard, rotation_tile;
    uint32_t dark_level, bright_level;
    double scale, link_threshold, residual, max_angle, rotation_gap, max_mad;
} MarsProcessingOptions;
int mars_isp_swap_options_v1(MarsProcessingOptions *options);
/* Returns previous calling-thread override or -1 on invalid input. */
int mars_isp_swap_thread_limit_v1(uint32_t threads);
/* Thread-local SIMD coefficients. 0 = corrected, 1 = legacy. Returns previous mode or -1. */
int mars_isp_swap_legacy_malvar_v1(int value);

typedef struct {
    double min_focus, min_focus_ratio, min_mean, max_mean, max_clipped_pct, max_dark_pct, duplicate_mae;
    size_t lookback;
} MarsQualityLimits;

enum {
    MARS_LOW_FOCUS = 1, MARS_OVEREXPOSED = 2,
    MARS_UNDEREXPOSED = 4, MARS_DUPLICATE = 8
};

typedef struct {
    double focus, focus_threshold, mean, clipped_pct, dark_pct, mae;
    size_t reference;
    uint32_t reasons;
} MarsFrameQuality;

/* Matching uint8 frames >=3x3. One output per frame. reference is a zero-based
 * source index or SIZE_MAX when mae=-1. lookback=0 disables duplicate checks. */
int mars_isp_stitch_quality_v1(const MarsStitchFrame *frames, size_t count,
    const MarsQualityLimits *limits, MarsFrameQuality *out);

typedef struct {
    double x, y, dx, dy, confidence, phase_gap;
    uint32_t method, levels, linked;
} MarsPyramidPlacement;

/* Forward frame origins, one result per input. method: 0 origin, 1 phase,
 * 2 SAD, 3 ZNCC. Returns 0 on success, -1 for invalid input, positive
 * zero-based index of the first frame with no reliable match otherwise. */
int mars_isp_stitch_pyramid_v1(
    const MarsStitchFrame *frames, size_t count, size_t min_overlap, size_t max_drift,
    uint32_t vertical, uint32_t sad, double phase_threshold, double min_confidence,
    uint32_t correct_drift, MarsPyramidPlacement *out);
/* Small rotation in degrees using the sign of mars_isp_rotate_v1.
 * out = angle, mean phase gap, median absolute angle deviation. */
int mars_isp_estimate_rotation_v1(
    MarsStitchFrame reference, MarsStitchFrame moving, ptrdiff_t dx, ptrdiff_t dy,
    double out[3]);
/* Close one unwrapped turn. out = overlap, transverse drift, ZNCC.
 * Release the returned image with mars_isp_stitch_free_v1. */
MarsStitchResult mars_isp_close_panorama_v1(
    MarsStitchFrame frame, size_t min_overlap, size_t max_overlap, size_t max_drift,
    uint32_t vertical, double min_confidence, double out[3]);
MarsStitchResult mars_isp_stitch_placed_v1(
    const MarsStitchFrame *frames, const ptrdiff_t *placements_xy,
    size_t frame_count, const MarsStitchConfig *cfg_ptr);
MarsStitchAlignment mars_isp_stitch_align_sad_v1(
    MarsStitchFrame prev, MarsStitchFrame next,
    size_t min_overlap_x, size_t max_overlap_x, ptrdiff_t max_dy,
    size_t stride_step, int32_t axis, int32_t metric, float roi_margin, int32_t coarse_to_fine);
MarsStitchResult mars_isp_stitch_equalize_ramp_v1(
    MarsStitchFrame strip, MarsStitchFrame tail,
    size_t smooth_radius, float gain_min, float gain_max);
int32_t mars_isp_stitch_align_vertical_sectors_v1(
    const float *top, size_t rows, size_t cols, const float *bottom,
    size_t sectors, size_t start_row, size_t end_row,
    float *out_shifts, float *out_nccs);
int32_t mars_isp_stitch_align_horizontal_sectors_v1(
    const float *sa, size_t band, size_t cols, const float *sb,
    size_t sectors, size_t limit, float *out_dxs, float *out_nccs);
MarsStitchResult mars_isp_stitch_vertical_seam_v1(
    MarsStitchFrame top, MarsStitchFrame bottom,
    size_t dy, size_t feather_radius, int32_t gain_match,
    float gain_min, float gain_max);
#ifdef __cplusplus
}
#endif

#endif
