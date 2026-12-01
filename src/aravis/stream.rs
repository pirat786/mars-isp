use super::*;
use core::ffi::c_long;
use core::ptr::{copy_nonoverlapping, null_mut};

const NO_FRAME: c_int = 1;
const UNSUPPORTED_FRAME: c_int = -7;
const CLOCK_MONOTONIC: c_int = 1;

#[repr(C)]
struct Timespec {
    seconds: c_long,
    nanoseconds: c_long,
}

unsafe extern "C" {
    fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
}

fn monotonic_ns() -> u64 {
    let mut now = Timespec { seconds: 0, nanoseconds: 0 };
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut now) };
    now.seconds as u64 * 1_000_000_000 + now.nanoseconds as u64
}

struct BayerTarget {
    data: NonNull<u8>,
    width: c_int,
    height: c_int,
}

impl BayerTarget {
    fn new(data: *mut u8, width: c_int, height: c_int) -> Option<Self> {
        if width <= 0 || height <= 0 {
            return None;
        }
        Some(Self { data: NonNull::new(data)?, width, height })
    }

    unsafe fn copy_from(&self, lib: &Library, buffer: Object) -> c_int {
        bind!(lib, status, c"arv_buffer_get_status", IntegerGetter);
        bind!(lib, width, c"arv_buffer_get_image_width", IntegerGetter);
        bind!(lib, height, c"arv_buffer_get_image_height", IntegerGetter);
        bind!(lib, format, c"arv_buffer_get_image_pixel_format", unsafe extern "C" fn(Object) -> c_uint);
        bind!(lib, padding, c"arv_buffer_get_image_padding", unsafe extern "C" fn(Object, *mut c_int, *mut c_int));
        bind!(lib, data, c"arv_buffer_get_image_data", unsafe extern "C" fn(Object, *mut usize) -> *const u8);

        unsafe {
            if status(buffer) != 0 {
                return NO_FRAME;
            }
            if width(buffer) != self.width || height(buffer) != self.height
                || !matches!(format(buffer), 0x0108_0008..=0x0108_000b)
            {
                return UNSUPPORTED_FRAME;
            }
            let mut row_padding = 0;
            padding(buffer, &mut row_padding, null_mut());
            if row_padding != 0 {
                return UNSUPPORTED_FRAME;
            }

            let Some(bytes) = (self.width as usize).checked_mul(self.height as usize) else {
                return UNSUPPORTED_FRAME;
            };
            let mut available = 0;
            let image = data(buffer, &mut available);
            if image.is_null() || available < bytes {
                return UNSUPPORTED_FRAME;
            }
            copy_nonoverlapping(image, self.data.as_ptr(), bytes);
        }
        0
    }
}

/// Copy a borrowed Aravis buffer for comparison with the caller's current reader.
///
/// # Safety
/// The ArvBuffer must stay valid for the call. The destination must be
/// writable for width * height bytes and disjoint from the source image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_aravis_copy_bayer8_v1(
    buffer: Object,
    dst: *mut u8,
    width: c_int,
    height: c_int,
) -> c_int {
    let Some(target) = BayerTarget::new(dst, width, height) else {
        return INVALID_ARGUMENT;
    };
    if buffer.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis_shared(|lib| unsafe { target.copy_from(lib, buffer) })
}

/// Take the most recent Bayer8 frame and return all buffers to Aravis.
///
/// # Safety
/// Keep the ArvStream alive for the call and use a single consumer.
/// The destination must be writable for width * height bytes, and
/// wait_ns must point to a writable u64 separate from the destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_aravis_read_bayer8_v1(
    stream: Object,
    timeout_us: u64,
    dst: *mut u8,
    width: c_int,
    height: c_int,
    wait_ns: *mut u64,
) -> c_int {
    let Some(target) = BayerTarget::new(dst, width, height) else {
        return INVALID_ARGUMENT;
    };
    if stream.is_null() || timeout_us == 0 || wait_ns.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis_shared(|lib| {
        bind!(lib, pop, c"arv_stream_timeout_pop_buffer", unsafe extern "C" fn(Object, u64) -> Object);
        bind!(lib, try_pop, c"arv_stream_try_pop_buffer", unsafe extern "C" fn(Object) -> Object);
        bind!(lib, push, c"arv_stream_push_buffer", unsafe extern "C" fn(Object, Object));
        unsafe {
            let start = monotonic_ns();
            let mut buffer = pop(stream, timeout_us);
            if buffer.is_null() {
                return NO_FRAME;
            }
            for _ in 0..8 {
                let next = try_pop(stream);
                if next.is_null() {
                    break;
                }
                push(stream, buffer);
                buffer = next;
            }
            *wait_ns = monotonic_ns().saturating_sub(start);
            let result = target.copy_from(lib, buffer);
            push(stream, buffer);
            result
        }
    })
}
