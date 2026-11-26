//! Owned camera and stream handles for Python clients that do not use PyGObject.
use super::*;

type Simple = unsafe extern "C" fn(Object, ErrorOut);
type SetRegion = unsafe extern "C" fn(Object, c_int, c_int, c_int, c_int, ErrorOut);
type GetRegion = unsafe extern "C" fn(Object, *mut c_int, *mut c_int, *mut c_int, *mut c_int, ErrorOut);

fn checked(lib: &Library, call: impl FnOnce(ErrorOut) -> c_int) -> c_int {
    bind!(lib, release, c"g_error_free", Release);
    let mut error = null_mut();
    let status = call(&mut error);
    if error.is_null() {
        return status;
    }
    unsafe { release(error) };
    ACQUISITION_FAILED
}

// Exported handle and output pointers are supplied by the Python bindings.
// A successful open/create transfers one GObject reference, released by close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_open_v1(id: *const c_char, out: *mut Object) -> c_int {
    if id.is_null() || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, open, c"arv_camera_new", unsafe extern "C" fn(*const c_char, ErrorOut) -> Object);
        bind!(lib, unref, c"g_object_unref", Release);
        let mut camera = null_mut();
        let status = checked(lib, |error| {
            camera = unsafe { open(id, error) };
            if camera.is_null() { OPEN_FAILED } else { 0 }
        });
        if status != 0 {
            if !camera.is_null() {
                unsafe { unref(camera) };
            }
            return OPEN_FAILED;
        }
        unsafe { *out = camera };
        0
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_unref_v1(object: Object) {
    // Release must remain possible even while another client is waiting for a frame.
    if let Some(lib) = Library::open() {
        if let Some(unref) = unsafe { lib.symbol::<Release>(c"g_object_unref") } {
            if !object.is_null() {
                unsafe { unref(object) };
            }
        }
    }
}

macro_rules! action {
    ($export:ident, $symbol:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $export(camera: Object) -> c_int {
            if camera.is_null() {
                return INVALID_ARGUMENT;
            }
            with_aravis(|lib| {
                bind!(lib, action, $symbol, Simple);
                checked(lib, |error| {
                    unsafe { action(camera, error) };
                    0
                })
            })
        }
    };
}
action!(mars_aravis_start_v1, c"arv_camera_start_acquisition");
action!(mars_aravis_stop_v1, c"arv_camera_stop_acquisition");
action!(mars_aravis_software_trigger_v1, c"arv_camera_software_trigger");

macro_rules! feature {
    ($set:ident, $get:ident, $set_name:literal, $get_name:literal, $kind:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $set(camera: Object, feature: *const c_char, value: $kind) -> c_int {
            if camera.is_null() || feature.is_null() {
                return INVALID_ARGUMENT;
            }
            with_aravis(|lib| {
                bind!(lib, set, $set_name, unsafe extern "C" fn(Object, *const c_char, $kind, ErrorOut));
                checked(lib, |error| {
                    unsafe { set(camera, feature, value, error) };
                    0
                })
            })
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $get(camera: Object, feature: *const c_char, value: *mut $kind) -> c_int {
            if camera.is_null() || feature.is_null() || value.is_null() {
                return INVALID_ARGUMENT;
            }
            with_aravis(|lib| {
                bind!(lib, get, $get_name, unsafe extern "C" fn(Object, *const c_char, ErrorOut) -> $kind);
                checked(lib, |error| {
                    unsafe { *value = get(camera, feature, error) };
                    0
                })
            })
        }
    };
}
feature!(mars_aravis_set_float_v1, mars_aravis_get_float_v1,
    c"arv_camera_set_float", c"arv_camera_get_float", f64);
feature!(mars_aravis_set_integer_v1, mars_aravis_get_integer_v1,
    c"arv_camera_set_integer", c"arv_camera_get_integer", i64);
feature!(mars_aravis_set_boolean_v1, mars_aravis_get_boolean_v1,
    c"arv_camera_set_boolean", c"arv_camera_get_boolean", c_int);
feature!(mars_aravis_set_string_v1, mars_aravis_get_string_v1,
    c"arv_camera_set_string", c"arv_camera_get_string", *const c_char);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_execute_v1(camera: Object, name: *const c_char) -> c_int {
    if camera.is_null() || name.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, execute, c"arv_camera_execute_command", unsafe extern "C" fn(Object, *const c_char, ErrorOut));
        checked(lib, |error| {
            unsafe { execute(camera, name, error) };
            0
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_set_region_v1(camera: Object, x: c_int, y: c_int, w: c_int, h: c_int) -> c_int {
    if camera.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, set, c"arv_camera_set_region", SetRegion);
        checked(lib, |error| {
            unsafe { set(camera, x, y, w, h, error) };
            0
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_region_v1(camera: Object, out: *mut [c_int; 4]) -> c_int {
    if camera.is_null() || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, get, c"arv_camera_get_region", GetRegion);
        checked(lib, |error| {
            let out = out.cast::<c_int>();
            unsafe { get(camera, out, out.add(1), out.add(2), out.add(3), error) };
            0
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_set_binning_v1(camera: Object, x: c_int, y: c_int) -> c_int {
    if camera.is_null() || x <= 0 || y <= 0 {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, set, c"arv_camera_set_binning", unsafe extern "C" fn(Object, c_int, c_int, ErrorOut));
        checked(lib, |error| {
            unsafe { set(camera, x, y, error) };
            0
        })
    })
}

macro_rules! dimension_pair {
    ($export:ident, $symbol:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $export(camera: Object, out: *mut [c_int; 2]) -> c_int {
            if camera.is_null() || out.is_null() {
                return INVALID_ARGUMENT;
            }
            with_aravis(|lib| {
                bind!(lib, get, $symbol, unsafe extern "C" fn(Object, *mut c_int, *mut c_int, ErrorOut));
                checked(lib, |error| {
                    let out = out.cast::<c_int>();
                    unsafe { get(camera, out, out.add(1), error) };
                    0
                })
            })
        }
    };
}
dimension_pair!(mars_aravis_sensor_size_v1, c"arv_camera_get_sensor_size");
dimension_pair!(mars_aravis_width_bounds_v1, c"arv_camera_get_width_bounds");
dimension_pair!(mars_aravis_height_bounds_v1, c"arv_camera_get_height_bounds");

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_integer_increment_v1(
    camera: Object, name: *const c_char, out: *mut i64,
) -> c_int {
    if camera.is_null() || name.is_null() || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, get, c"arv_camera_get_integer_increment",
            unsafe extern "C" fn(Object, *const c_char, ErrorOut) -> i64);
        checked(lib, |error| {
            unsafe { *out = get(camera, name, error) };
            0
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_configure_trigger_v1(camera: Object, enable: c_int) -> c_int {
    if camera.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, set, c"arv_camera_set_string",
            unsafe extern "C" fn(Object, *const c_char, *const c_char, ErrorOut));
        let set = |feature: &CStr, value: &CStr| {
            checked(lib, |error| {
                unsafe { set(camera, feature.as_ptr(), value.as_ptr(), error) };
                0
            }) == 0
        };
        if enable != 0 {
            for selector in [c"FrameStart", c"AcquisitionStart", c"ExposureStart"] {
                set(c"TriggerSelector", selector);
                if (set(c"TriggerSource", c"Software") || set(c"TriggerSource", c"SoftwareTrigger"))
                    && set(c"TriggerMode", c"On")
                {
                    return 1;
                }
            }
        }
        set(c"TriggerMode", c"Off");
        0
    })
}

mod frames;
mod policy;
