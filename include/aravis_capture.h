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
#ifdef __cplusplus
}
#endif

#endif
