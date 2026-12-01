use super::*;

type StreamCallback = unsafe extern "C" fn(Object, c_int, Object);
type StreamCreate = unsafe extern "C" fn(Object, Option<StreamCallback>, Object, ErrorOut) -> Object;
type QueueBuffer = unsafe extern "C" fn(Object, Object);

#[repr(C)]
pub struct FrameInfo {
    buffer: Object,
    data: *const u8,
    size: usize,
    width: c_int,
    height: c_int,
    padding: c_int,
    status: c_int,
    pixel_format: c_uint,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_stream_v1(camera: Object, count: c_uint, out: *mut Object) -> c_int {
    if camera.is_null() || !(1..=64).contains(&count) || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, create, c"arv_camera_create_stream", StreamCreate);
        bind!(lib, payload, c"arv_camera_get_payload", unsafe extern "C" fn(Object, ErrorOut) -> c_uint);
        bind!(lib, allocate, c"arv_buffer_new_allocate", unsafe extern "C" fn(usize) -> Object);
        bind!(lib, push, c"arv_stream_push_buffer", QueueBuffer);
        bind!(lib, unref, c"g_object_unref", Release);
        let mut size = 0;
        let status = checked(lib, |error| {
            size = unsafe { payload(camera, error) } as usize;
            if size == 0 { ACQUISITION_FAILED } else { 0 }
        });
        if status != 0 {
            return status;
        }
        let mut stream = null_mut();
        let status = checked(lib, |error| {
            stream = unsafe { create(camera, None, null_mut(), error) };
            if stream.is_null() { ACQUISITION_FAILED } else { 0 }
        });
        if status != 0 {
            if !stream.is_null() {
                unsafe { unref(stream) };
            }
            return status;
        }
        for _ in 0..count {
            let buf = unsafe { allocate(size) };
            if buf.is_null() {
                unsafe { unref(stream) };
                return ACQUISITION_FAILED;
            }
            unsafe { push(stream, buf) };
        }
        unsafe { *out = stream };
        0
    })
}

// A popped frame remains borrowed by the caller until recycled. Pointer outputs
// are not valid after the buffer is queued or released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_pop_v1(stream: Object, timeout_us: u64, latest: c_int, out: *mut FrameInfo) -> c_int {
    if stream.is_null() || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis_shared(|lib| {
        bind!(lib, wait, c"arv_stream_timeout_pop_buffer", unsafe extern "C" fn(Object, u64) -> Object);
        bind!(lib, poll, c"arv_stream_try_pop_buffer", unsafe extern "C" fn(Object) -> Object);
        bind!(lib, push, c"arv_stream_push_buffer", QueueBuffer);
        bind!(lib, status, c"arv_buffer_get_status", IntegerGetter);
        bind!(lib, width, c"arv_buffer_get_image_width", IntegerGetter);
        bind!(lib, height, c"arv_buffer_get_image_height", IntegerGetter);
        bind!(lib, format, c"arv_buffer_get_image_pixel_format", unsafe extern "C" fn(Object) -> c_uint);
        bind!(lib, padding, c"arv_buffer_get_image_padding", unsafe extern "C" fn(Object, *mut c_int, *mut c_int));
        bind!(lib, data, c"arv_buffer_get_image_data", unsafe extern "C" fn(Object, *mut usize) -> *const u8);
        unsafe {
            let mut buffer = if timeout_us == 0 { poll(stream) } else { wait(stream, timeout_us) };
            if buffer.is_null() {
                return 1;
            }
            if latest != 0 {
                for _ in 0..8 {
                    let next = poll(stream);
                    if next.is_null() {
                        break;
                    }
                    push(stream, buffer);
                    buffer = next;
                }
            }
            let mut result = FrameInfo {
                buffer, data: core::ptr::null(), size: 0, width: 0, height: 0,
                padding: 0, status: status(buffer), pixel_format: 0,
            };
            if result.status == 0 {
                result.width = width(buffer);
                result.height = height(buffer);
                result.pixel_format = format(buffer);
                padding(buffer, &mut result.padding, null_mut());
                result.data = data(buffer, &mut result.size);
            }
            *out = result;
            0
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_requeue_v1(stream: Object, buffer: Object) {
    // Aravis queues are thread-safe, and release must not depend on another
    // camera releasing the discovery/capture gate.
    if let Some(lib) = Library::open() {
        if let Some(push) = unsafe { lib.symbol::<QueueBuffer>(c"arv_stream_push_buffer") } {
            if !stream.is_null() && !buffer.is_null() {
                unsafe { push(stream, buffer) };
            }
        }
    }
}
