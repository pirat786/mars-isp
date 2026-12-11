//! TurboJPEG encoding with accurate DCT and explicit subsampling.
use super::*;
use core::ffi::c_ulong;

type InitCompress = unsafe extern "C" fn() -> Object;
type Compressor = unsafe extern "C" fn(
    Object, *const u8, c_int, c_int, c_int, c_int, *mut *mut u8,
    *mut c_ulong, c_int, c_int, c_int,
) -> c_int;
type DestroyCompress = unsafe extern "C" fn(Object) -> c_int;
type FreeBuffer = unsafe extern "C" fn(*mut u8);
type JpegVisitor = unsafe extern "C" fn(*const u8, usize, Object);

static TURBOJPEG_HANDLE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static TJ_INIT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static TJ_COMPRESS: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static TJ_DESTROY: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static TJ_FREE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

struct TurboJpegApi {
    init: InitCompress,
    compress: Compressor,
    destroy: DestroyCompress,
    free: FreeBuffer,
}

unsafe fn load_symbol<T: Copy>(lib: &Library, slot: &AtomicPtr<c_void>, name: &CStr) -> Option<T> {
    let cached = slot.load(Ordering::Acquire);
    let ptr = if !cached.is_null() {
        cached
    } else {
        let sym = unsafe { lib.symbol::<*mut c_void>(name) }?;
        slot.store(sym, Ordering::Release);
        sym
    };
    Some(unsafe { core::mem::transmute_copy(&ptr) })
}

fn load_turbojpeg() -> Option<TurboJpegApi> {
    let lib = Library::open_cached(&TURBOJPEG_HANDLE, c"libturbojpeg.so.0")?;
    unsafe {
        Some(TurboJpegApi {
            init: load_symbol(&lib, &TJ_INIT, c"tjInitCompress")?,
            compress: load_symbol(&lib, &TJ_COMPRESS, c"tjCompress2")?,
            destroy: load_symbol(&lib, &TJ_DESTROY, c"tjDestroy")?,
            free: load_symbol(&lib, &TJ_FREE, c"tjFree")?,
        })
    }
}

#[cfg(not(target_os = "android"))]
struct CachedEncoder {
    handle: Object,
    destroy: DestroyCompress,
}

#[cfg(not(target_os = "android"))]
impl Drop for CachedEncoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
        }
    }
}

#[cfg(not(target_os = "android"))]
std::thread_local! {
    static THREAD_ENCODER: core::cell::RefCell<Option<CachedEncoder>> = const { core::cell::RefCell::new(None) };
}

fn encode_with_handle(
    api: &TurboJpegApi,
    encoder: Object,
    src: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    bgr: c_int,
    full_chroma: c_int,
    visit: JpegVisitor,
    context: Object,
) -> c_int {
    const ACCURATE_DCT: c_int = 4096;
    const RGB: c_int = 0;
    const BGR: c_int = 1;
    const CHROMA_444: c_int = 0;
    const CHROMA_420: c_int = 2;

    let layout = if bgr == 0 { RGB } else { BGR };
    let sampling = if full_chroma == 0 { CHROMA_420 } else { CHROMA_444 };
    let mut data = null_mut();
    let mut size = 0;
    unsafe {
        let result = (api.compress)(
            encoder, src, width, width * 3, height, layout, &mut data, &mut size,
            sampling, quality, ACCURATE_DCT,
        );
        let valid = result == 0 && !data.is_null() && size > 0;
        if valid {
            visit(data, size as usize, context);
        }
        if !data.is_null() {
            (api.free)(data);
        }
        if valid { 0 } else { ACQUISITION_FAILED }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_jpeg_v1(
    src: *const u8, width: c_int, height: c_int, quality: c_int,
    bgr: c_int, full_chroma: c_int, visitor: Option<JpegVisitor>, context: Object,
) -> c_int {
    let Some(visit) = visitor else { return INVALID_ARGUMENT };
    if src.is_null() || width <= 0 || height <= 0 || width > c_int::MAX / 3
        || !(1..=100).contains(&quality) {
        return INVALID_ARGUMENT;
    }
    let Some(api) = load_turbojpeg() else {
        #[cfg(not(target_os = "android"))]
        {
            let w = width as usize;
            let h = height as usize;
            let Some(bytes) = w.checked_mul(h).and_then(|p| p.checked_mul(3)) else {
                return INVALID_ARGUMENT;
            };
            let slice = unsafe { core::slice::from_raw_parts(src, bytes) };
            let Some(jpeg) = crate::codecs::jpeg::encode_jpeg_parallel(
                slice, w, h, quality, bgr != 0, full_chroma != 0,
            ) else {
                return ACQUISITION_FAILED;
            };
            unsafe { visit(jpeg.as_ptr(), jpeg.len(), context) };
            return 0;
        }
        #[cfg(target_os = "android")]
        return UNAVAILABLE;
    };

    #[cfg(not(target_os = "android"))]
    {
        return THREAD_ENCODER.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                let handle = unsafe { (api.init)() };
                if handle.is_null() {
                    return ACQUISITION_FAILED;
                }
                *slot = Some(CachedEncoder { handle, destroy: api.destroy });
            }
            let encoder = slot.as_ref().map_or(null_mut(), |e| e.handle);
            encode_with_handle(
                &api, encoder, src, width, height, quality, bgr, full_chroma, visit, context,
            )
        });
    }

    #[cfg(target_os = "android")]
    unsafe {
        let encoder = (api.init)();
        if encoder.is_null() {
            return ACQUISITION_FAILED;
        }
        let status = encode_with_handle(
            &api, encoder, src, width, height, quality, bgr, full_chroma, visit, context,
        );
        (api.destroy)(encoder);
        status
    }
}
