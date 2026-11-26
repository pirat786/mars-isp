//! Mars capture policy applied through the Aravis camera feature API.
use super::*;

type SetString = unsafe extern "C" fn(Object, *const c_char, *const c_char, ErrorOut);
type GetString = unsafe extern "C" fn(Object, *const c_char, ErrorOut) -> *const c_char;
type SetNumber<T> = unsafe extern "C" fn(Object, *const c_char, T, ErrorOut);
type DimensionPair = unsafe extern "C" fn(Object, *mut c_int, *mut c_int, ErrorOut);
type GetIncrement = unsafe extern "C" fn(Object, *const c_char, ErrorOut) -> i64;

struct Features<'a> {
    lib: &'a Library,
    camera: Object,
    string: SetString,
    float: SetNumber<f64>,
    integer: SetNumber<i64>,
}

impl<'a> Features<'a> {
    fn load(lib: &'a Library, camera: Object) -> Option<Self> {
        unsafe {
            Some(Self {
                lib,
                camera,
                string: lib.symbol(c"arv_camera_set_string")?,
                float: lib.symbol(c"arv_camera_set_float")?,
                integer: lib.symbol(c"arv_camera_set_integer")?,
            })
        }
    }

    fn set<T>(&self, setter: SetNumber<T>, feature: &CStr, value: T) -> bool {
        checked(self.lib, |error| {
            unsafe { setter(self.camera, feature.as_ptr(), value, error) };
            0
        }) == 0
    }

    fn text(&self, feature: &CStr, value: &CStr) -> bool {
        self.set(self.string, feature, value.as_ptr())
    }

    fn number(&self, options: &[&CStr], value: f64) {
        if value.is_finite() {
            options.iter().any(|name| {
                self.set(self.float, name, value) || self.set(self.integer, name, value as i64)
            });
        }
    }
}

#[repr(C)]
pub struct Controls {
    exposure_mode: *const c_char,
    test_image: *const c_char,
    values: [f64; 7],
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_apply_controls_v1(camera: Object, controls: *const Controls) -> c_int {
    if camera.is_null() || controls.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        let Some(features) = Features::load(lib, camera) else { return UNAVAILABLE };
        bind!(lib, boolean, c"arv_camera_set_boolean", SetNumber<c_int>);
        let cfg = unsafe { &*controls };
        let [shutter, gain, brightness, contrast, saturation, sharpness, ev] = cfg.values;
        let exposure_mode = if !cfg.exposure_mode.is_null() {
            unsafe { CStr::from_ptr(cfg.exposure_mode) }
        } else if shutter.is_finite() {
            c"Off"
        } else {
            c"Continuous"
        };
        let test_image = if cfg.test_image.is_null() { c"Off" } else {
            unsafe { CStr::from_ptr(cfg.test_image) }
        };
        features.text(c"ExposureAuto", exposure_mode);
        features.number(&[c"ExposureTime", c"ExposureTimeAbs"], shutter);
        features.text(c"TestImageSelector", test_image);
        features.text(c"GainAuto", if gain.is_finite() { c"Off" } else { c"Continuous" });
        features.number(&[c"Gain", c"GainRaw", c"AnalogGain"], gain);
        features.set(boolean, c"ReverseX", 0);
        features.set(boolean, c"ReverseY", 0);
        features.number(&[c"Brightness", c"BlackLevel"], brightness);
        features.number(&[c"Contrast"], contrast);
        features.number(&[c"Saturation"], saturation);
        features.number(&[c"Sharpness"], sharpness);
        features.number(&[c"ExposureCompensation", c"EVCompensation"], ev);
        0
    })
}

const TEN: [(&CStr, u8); 8] = [
    (c"BayerRG10", 0), (c"BayerRG10Packed", 0),
    (c"BayerGB10", 3), (c"BayerGB10Packed", 3),
    (c"BayerGR10", 2), (c"BayerGR10Packed", 2),
    (c"BayerBG10", 1), (c"BayerBG10Packed", 1),
];
const EIGHT: [(&CStr, u8); 6] = [
    (c"BayerRG8", 0), (c"BayerGB8", 3), (c"BayerGR8", 2),
    (c"BayerBG8", 1), (c"RGB8", 4), (c"BGR8", 5),
];

#[repr(C)]
pub struct FrameFormat {
    name: [u8; 64],
    kind: u8,
    bits: u8,
    packing: u8,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_pick_format_v1(
    camera: Object, prefer_10bit: c_int, result: *mut FrameFormat,
) -> c_int {
    if camera.is_null() || result.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        bind!(lib, set, c"arv_camera_set_string", SetString);
        bind!(lib, get, c"arv_camera_get_string", GetString);
        let (first, second): (&[(&CStr, u8)], &[(&CStr, u8)]) =
            if prefer_10bit == 0 { (&EIGHT, &TEN) } else { (&TEN, &EIGHT) };
        for &(candidate, kind) in first.iter().chain(second) {
            if checked(lib, |error| {
                unsafe { set(camera, c"PixelFormat".as_ptr(), candidate.as_ptr(), error) };
                0
            }) != 0 {
                continue;
            }
            let mut actual = core::ptr::null();
            let status = checked(lib, |error| {
                actual = unsafe { get(camera, c"PixelFormat".as_ptr(), error) };
                0
            });
            let actual = if status == 0 && !actual.is_null() {
                let value = unsafe { CStr::from_ptr(actual) };
                if value.to_bytes().is_empty() { candidate } else { value }
            } else {
                candidate
            };
            let bytes = actual.to_bytes();
            let has = |part: &[u8]| bytes.windows(part.len()).any(|entry| entry == part);
            let ten = has(b"10");
            if (kind >= 4 && has(b"Bayer")) ||
                (candidate.to_bytes().windows(2).any(|entry| entry == b"10") && !ten) ||
                bytes.len() >= 64
            {
                continue;
            }
            let kind = [b"BayerRG", b"BayerBG", b"BayerGR", b"BayerGB"]
                .iter().position(|prefix| has(*prefix)).map_or(kind, |index| index as u8);
            let is_10_bit = ten && kind < 4;
            let packing = if !is_10_bit { 0 } else if has(b"Packed") || has(b"packed") { 2 } else { 1 };
            let mut format = FrameFormat { name: [0; 64], kind, bits: if is_10_bit { 10 } else { 8 }, packing };
            format.name[..bytes.len()].copy_from_slice(bytes);
            unsafe { *result = format };
            return 0;
        }
        1
    })
}

fn align(value: i64, increment: i64) -> i64 {
    let step = increment.max(4);
    value.div_euclid(step) * step
}

fn roi_region(
    full: [c_int; 4], bounds: [[c_int; 2]; 2], increments: [i64; 4], roi: [f64; 4],
) -> Option<[c_int; 4]> {
    let [x0, y0, x1, y1] = roi;
    let [_, _, fw, fh] = full.map(i64::from);
    if fw < 64 || fh < 64 || !roi.iter().all(|v| (0.0..=1.0).contains(v))
        || x1 <= x0 || y1 <= y0
    {
        return None;
    }
    let [[min_w, max_w], [min_h, max_h]] = bounds.map(|pair| pair.map(i64::from));
    let [ix, iy, iw, ih] = increments;
    let x = align((x0 * fw as f64) as i64, ix);
    let y = align((y0 * fh as f64) as i64, iy);
    let w = align(((x1 - x0) * fw as f64) as i64 + iw, iw).max(min_w);
    let h = align(((y1 - y0) * fh as f64) as i64 + ih, ih).max(min_h);
    let w = align(w.min(max_w - x), iw);
    let h = align(h.min(max_h - y), ih);
    if (w >= (fw as f64 * 0.96) as i64 && h >= (fh as f64 * 0.96) as i64)
        || w < min_w.max(64) || h < min_h.max(64)
    {
        return None;
    }
    Some([x as c_int, y as c_int, w as c_int, h as c_int])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_aravis_apply_roi_v1(
    camera: Object, roi: *const [f64; 4], out: *mut [c_int; 4],
) -> c_int {
    if camera.is_null() || roi.is_null() || out.is_null() {
        return INVALID_ARGUMENT;
    }
    with_aravis(|lib| {
        let Some(features) = Features::load(lib, camera) else { return UNAVAILABLE };
        bind!(lib, set_region, c"arv_camera_set_region", SetRegion);
        bind!(lib, get_region, c"arv_camera_get_region", GetRegion);
        bind!(lib, width_bounds, c"arv_camera_get_width_bounds", DimensionPair);
        bind!(lib, height_bounds, c"arv_camera_get_height_bounds", DimensionPair);
        bind!(lib, increment, c"arv_camera_get_integer_increment", GetIncrement);
        let read_region = || {
            let mut region = [0; 4];
            let ptr = region.as_mut_ptr();
            let status = checked(lib, |error| {
                unsafe { get_region(camera, ptr, ptr.add(1), ptr.add(2), ptr.add(3), error) };
                0
            });
            (status == 0).then_some(region)
        };
        let write_region = |[x, y, w, h]: [c_int; 4]| {
            checked(lib, |error| {
                unsafe { set_region(camera, x, y, w, h, error) };
                0
            }) == 0
        };
        let Some(full) = read_region() else { return 1 };
        let mut bounds = [[0; 2]; 2];
        for (get, pair) in [width_bounds, height_bounds].into_iter().zip(&mut bounds) {
            let ptr = pair.as_mut_ptr();
            if checked(lib, |error| {
                unsafe { get(camera, ptr, ptr.add(1), error) };
                0
            }) != 0 {
                return 1;
            }
        }
        let increments = [c"OffsetX", c"OffsetY", c"Width", c"Height"].map(|feature| {
            let mut value = 0;
            if checked(lib, |error| {
                value = unsafe { increment(camera, feature.as_ptr(), error) };
                0
            }) != 0 || !(1..=i64::from(c_int::MAX)).contains(&value) {
                16
            } else {
                value + (value % 2) * value
            }
        });
        let Some(desired @ [x, y, w, h]) = roi_region(full, bounds, increments, unsafe { *roi }) else {
            return 1;
        };
        let valid = |actual: &[c_int; 4]| {
            let [actual_x, actual_y, actual_w, actual_h] = *actual;
            actual_x == x && actual_y == y
                && actual_w >= bounds[0][0].max(64) && actual_h >= bounds[1][0].max(64)
                && i64::from(actual_w) <= i64::from(w) + increments[2]
                && i64::from(actual_h) <= i64::from(h) + increments[3]
        };
        features.number(&[c"OffsetX"], 0.0);
        features.number(&[c"OffsetY"], 0.0);
        let mut actual = if write_region(desired) { read_region().filter(valid) } else { None };
        if actual.is_none() {
            for (name, value) in [(c"Width", w), (c"Height", h), (c"OffsetX", x), (c"OffsetY", y)] {
                features.number(&[name], f64::from(value));
            }
            actual = read_region().filter(valid);
        }
        if let Some(region) = actual {
            unsafe { *out = region };
            0
        } else if write_region(full) && read_region() == Some(full) {
            1
        } else {
            RESTORE_FAILED
        }
    })
}
