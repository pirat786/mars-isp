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
#ifdef __cplusplus
}
#endif

#endif
