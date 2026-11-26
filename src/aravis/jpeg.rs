//! TurboJPEG encoding with accurate DCT and explicit subsampling.
use super::*;
use core::ffi::c_ulong;

type Compressor = unsafe extern "C" fn(
    Object, *const u8, c_int, c_int, c_int, c_int, *mut *mut u8,
    *mut c_ulong, c_int, c_int, c_int,
) -> c_int;
type JpegVisitor = unsafe extern "C" fn(*const u8, usize, Object);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_jpeg_v1(
    src: *const u8, width: c_int, height: c_int, quality: c_int,
    bgr: c_int, full_chroma: c_int, visitor: Option<JpegVisitor>, context: Object,
) -> c_int {
    const ACCURATE_DCT: c_int = 4096;
    const RGB: c_int = 0;
    const BGR: c_int = 1;
    const CHROMA_444: c_int = 0;
    const CHROMA_420: c_int = 2;
    let Some(visit) = visitor else { return INVALID_ARGUMENT };
    if src.is_null() || width <= 0 || height <= 0 || width > c_int::MAX / 3
        || !(1..=100).contains(&quality) {
        return INVALID_ARGUMENT;
    }
    let Some(lib) = Library::open_named(c"libturbojpeg.so.0", RTLD_NOW | RTLD_NODELETE) else {
        return UNAVAILABLE;
    };
    bind!(lib, init, c"tjInitCompress", unsafe extern "C" fn() -> Object);
    bind!(lib, compress, c"tjCompress2", Compressor);
    bind!(lib, destroy, c"tjDestroy", unsafe extern "C" fn(Object) -> c_int);
    bind!(lib, free, c"tjFree", unsafe extern "C" fn(*mut u8));
    unsafe {
        let encoder = init();
        if encoder.is_null() {
            return ACQUISITION_FAILED;
        }
        let layout = if bgr == 0 { RGB } else { BGR };
        let sampling = if full_chroma == 0 { CHROMA_420 } else { CHROMA_444 };
        let mut data = null_mut();
        let mut size = 0;
        let result = compress(
            encoder, src, width, width * 3, height, layout, &mut data, &mut size,
            sampling, quality, ACCURATE_DCT,
        );
        let valid = result == 0 && !data.is_null() && size > 0;
        if valid {
            visit(data, size as usize, context);
        }
        if !data.is_null() {
            free(data);
        }
        destroy(encoder);
        if valid { 0 } else { ACQUISITION_FAILED }
    }
}
