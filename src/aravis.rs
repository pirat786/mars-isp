//! Linux Aravis 0.8 adapter loaded on demand to keep the ISP independent.
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::ptr::{NonNull, null_mut};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

const UNAVAILABLE: c_int = -1;
const BUSY: c_int = -2;
const INVALID_ARGUMENT: c_int = -3;
const OPEN_FAILED: c_int = -4;
const ACQUISITION_FAILED: c_int = -5;
const RESTORE_FAILED: c_int = -6;
const RTLD_NOW: c_int = 2;
// GObject types are registered for the lifetime of the process.
const RTLD_NODELETE: c_int = 0x1000;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

static ARAVIS_HANDLE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

#[derive(Clone, Copy)]
struct Library(NonNull<c_void>);

impl Library {
    fn open() -> Option<Self> {
        Self::open_cached(&ARAVIS_HANDLE, c"libaravis-0.8.so.0")
    }

    fn open_cached(slot: &AtomicPtr<c_void>, name: &CStr) -> Option<Self> {
        let existing = slot.load(Ordering::Acquire);
        if let Some(ptr) = NonNull::new(existing) {
            return Some(Self(ptr));
        }
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_NODELETE) };
        let ptr = NonNull::new(handle)?;
        match slot.compare_exchange(null_mut(), ptr.as_ptr(), Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Some(Self(ptr)),
            Err(winner) => {
                unsafe { dlclose(ptr.as_ptr()) };
                NonNull::new(winner).map(Self)
            }
        }
    }

    unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Option<T> {
        let ptr = NonNull::new(unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) })?;
        // The caller supplies the exact C function pointer type for each symbol.
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
}

static ARAVIS_IN_USE: AtomicBool = AtomicBool::new(false);
struct AravisCall;
impl Drop for AravisCall {
    fn drop(&mut self) {
        ARAVIS_IN_USE.store(false, Ordering::Release);
    }
}

fn with_aravis(run: impl FnOnce(&Library) -> c_int) -> c_int {
    if ARAVIS_IN_USE.swap(true, Ordering::Acquire) {
        return BUSY;
    }
    let _call = AravisCall;
    Library::open().map_or(UNAVAILABLE, |lib| run(&lib))
}

fn with_aravis_shared(run: impl FnOnce(&Library) -> c_int) -> c_int {
    Library::open().map_or(UNAVAILABLE, |lib| run(&lib))
}

macro_rules! bind {
    ($lib:ident, $name:ident, $symbol:literal, $signature:ty) => {
        let Some($name): Option<$signature> = (unsafe { $lib.symbol($symbol) }) else {
            return UNAVAILABLE;
        };
    };
}

type DeviceField = unsafe extern "C" fn(c_uint) -> *const c_char;
type DeviceVisitor = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut c_void);

/// Enumerate cameras through Aravis without opening a capture session.
///
/// # Safety
/// The visitor must be valid for this call. Copy the nullable C strings before
/// returning. Do not change the Aravis device list inside the visitor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_aravis_discover_v1(
    visitor: Option<DeviceVisitor>,
    context: *mut c_void,
) -> c_int {
    let Some(visit) = visitor else {
        return INVALID_ARGUMENT;
    };
    with_aravis(|lib| {
        bind!(lib, update, c"arv_update_device_list", unsafe extern "C" fn());
        bind!(lib, count, c"arv_get_n_devices", unsafe extern "C" fn() -> c_uint);
        bind!(lib, id, c"arv_get_device_id", DeviceField);
        bind!(lib, protocol, c"arv_get_device_protocol", DeviceField);
        bind!(lib, serial, c"arv_get_device_serial_nbr", DeviceField);
        unsafe {
            update();
            for index in 0..count() {
                visit(id(index), protocol(index), serial(index), context);
            }
        }
        0
    })
}

type Object = *mut c_void;
type ErrorOut = *mut *mut c_void;
type Release = unsafe extern "C" fn(Object);
type IntegerGetter = unsafe extern "C" fn(Object) -> c_int;
type FrameVisitor = unsafe extern "C" fn(*const u8, usize, c_int, c_int, c_uint, *mut c_void);

struct OwnedObject(NonNull<c_void>, Release);
impl Drop for OwnedObject {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

/// Capture one raw image and restore the previous acquisition mode.
///
/// # Safety
/// The ID must point to a valid NUL-terminated device ID. The visitor can read
/// the image buffer only during the callback. Keep other capture clients idle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_aravis_capture_v1(
    id: *const c_char,
    timeout_us: u64,
    visitor: Option<FrameVisitor>,
    context: *mut c_void,
) -> c_int {
    let Some(visit) = visitor else {
        return INVALID_ARGUMENT;
    };
    if id.is_null() || timeout_us == 0 {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, unref, c"g_object_unref", Release);
        bind!(lib, free_error, c"g_error_free", Release);
        bind!(lib, open, c"arv_camera_new", unsafe extern "C" fn(*const c_char, ErrorOut) -> Object);
        bind!(lib, mode, c"arv_camera_get_acquisition_mode", unsafe extern "C" fn(Object, ErrorOut) -> c_int);
        bind!(lib, restore, c"arv_camera_set_acquisition_mode", unsafe extern "C" fn(Object, c_int, ErrorOut));
        bind!(lib, acquire, c"arv_camera_acquisition", unsafe extern "C" fn(Object, u64, ErrorOut) -> Object);
        bind!(lib, status, c"arv_buffer_get_status", IntegerGetter);
        bind!(lib, width, c"arv_buffer_get_image_width", IntegerGetter);
        bind!(lib, height, c"arv_buffer_get_image_height", IntegerGetter);
        bind!(lib, pixel_format, c"arv_buffer_get_image_pixel_format", unsafe extern "C" fn(Object) -> c_uint);
        bind!(lib, data, c"arv_buffer_get_image_data", unsafe extern "C" fn(Object, *mut usize) -> *const u8);

        unsafe {
            let Some(camera) = NonNull::new(open(id, null_mut())).map(|p| OwnedObject(p, unref)) else {
                return OPEN_FAILED;
            };
            let camera_ptr = camera.0.as_ptr();
            let mut error = null_mut();
            let previous = mode(camera_ptr, &mut error);
            if !error.is_null() {
                free_error(error);
                return ACQUISITION_FAILED;
            }
            let buffer = NonNull::new(acquire(camera_ptr, timeout_us, &mut error))
                .map(|p| OwnedObject(p, unref));
            let acquired = error.is_null();
            if !acquired {
                free_error(error);
                error = null_mut();
            }
            restore(camera_ptr, previous, &mut error);
            if !error.is_null() {
                free_error(error);
                return RESTORE_FAILED;
            }
            let Some(buffer) = buffer.filter(|_| acquired) else {
                return ACQUISITION_FAILED;
            };
            let buffer_ptr = buffer.0.as_ptr();
            if status(buffer_ptr) != 0 {
                return ACQUISITION_FAILED;
            }
            let mut size = 0;
            let image = data(buffer_ptr, &mut size);
            let (w, h) = (width(buffer_ptr), height(buffer_ptr));
            if image.is_null() || size == 0 || w <= 0 || h <= 0 {
                return ACQUISITION_FAILED;
            }
            visit(image, size, w, h, pixel_format(buffer_ptr), context);
            0
        }
    })
}

mod stream;
mod session;
mod jpeg;
