#![cfg_attr(target_os = "android", no_std)]

#[cfg(target_os = "android")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod aravis;

mod bayer;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Apply three channel-major WB tables, a row-major Q10 matrix and a tone table.
///
/// # Safety
/// `src` and `dst` must be valid for `pixels * 3` bytes and either identical
/// or disjoint. `matrix`, `wb` and `tone` must point to immutable arrays of
/// 9, 768 and 256 elements, disjoint from the destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_isp_apply_v1(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) {
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    #[cfg(target_arch = "aarch64")]
    let processed = unsafe { neon::apply(src, dst, pixels, matrix, wb, tone) };
    #[cfg(not(target_arch = "aarch64"))]
    let processed = 0;

    for i in processed..pixels {
        unsafe {
            let input = src.add(3 * i);
            let output = dst.add(3 * i);
            let r = i32::from(wb[0][usize::from(*input)]);
            let g = i32::from(wb[1][usize::from(*input.add(1))]);
            let b = i32::from(wb[2][usize::from(*input.add(2))]);
            for (channel, coefficients) in matrix.chunks_exact(3).enumerate() {
                let sum = r * i32::from(coefficients[0])
                    + g * i32::from(coefficients[1])
                    + b * i32::from(coefficients[2]);
                let corrected = ((sum + 512) >> 10).clamp(0, 255) as usize;
                *output.add(channel) = tone[corrected];
            }
        }
    }
}
