//! Packed and planar camera frames to RGB8/BGR8.
#[repr(C)]
pub struct Plane {
    data: *const u8,
    len: usize,
    stride: usize,
}

fn yuv(y: u8, u: u8, v: u8, full: bool, hd: bool) -> [u8; 3] {
    let (kr, kb) = if hd { (0.2126, 0.0722) } else { (0.299, 0.114) };
    let luma = if full { y as f64 } else { (y as f64 - 16.0) * (255.0 / 219.0) };
    let scale = if full { 1.0 } else { 255.0 / 224.0 };
    let r = 2.0 * (1.0 - kr) * scale * (v as f64 - 128.0);
    let b = 2.0 * (1.0 - kb) * scale * (u as f64 - 128.0);
    let g = -(kr * r + kb * b) / (1.0 - kr - kb);
    [r,g,b].map(|c| (luma + c).round().clamp(0.0, 255.0) as u8)
}

/// # Safety
/// planes must cover count descriptors with buffers of the declared byte lengths.
/// dst must be writable and disjoint for width * height * 3 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_camera_rgb_v1(
    planes: *const Plane, count: usize, dst: *mut u8, w: usize, h: usize, format: u32, flags: u32,
) -> i32 {
    let Some(n) = crate::checked_samples(w,h,3) else { return -1 };
    let required = match format {
        0 | 1 => 2, 2 | 3 => 3, 4..=7 => 1, _ => return -1,
    };
    if count != required || flags > 7 || (format < 6 && w%2 != 0) || (format < 4 && h%2 != 0) {
        return -1;
    }
    let Some(desc) = (unsafe { crate::ffi_slice(planes, count) }) else { return -1 };
    let mut src: [&[u8]; 3] = [&[]; 3];
    let mut stride = [0; 3];
    for (i,p) in desc.iter().enumerate() {
        let (width,height) = if i == 0 { (if format >= 4 {2*w} else {w}, h) }
            else { (if format < 2 {w} else {w/2}, h/2) };
        let Some(len) = (height-1).checked_mul(p.stride).and_then(|v| v.checked_add(width)) else { return -1 };
        if p.stride < width || len > p.len { return -1; }
        let Some(bytes) = (unsafe { crate::ffi_slice(p.data, len) }) else { return -1 };
        src[i] = bytes;
        stride[i] = p.stride;
    }
    let Some(out) = (unsafe { crate::ffi_slice_mut(dst, n) }) else { return -1 };
    let (full, hd, bgr) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
    crate::parallel_rows_mut(out, 3*w, h, w*h, 65_536, |y0, block| {
        for (dy,row) in block.chunks_exact_mut(w*3).enumerate() {
            let y = y0 + dy;
            let a = &src[0][y*stride[0]..];
            for (x,pixel) in row.chunks_exact_mut(3).enumerate() {
                let mut rgb = match format {
                    0 | 1 => {
                        let j = y/2*stride[1] + x/2*2;
                        let k = format as usize;
                        yuv(a[x], src[1][j+k], src[1][j+1-k], full, hd)
                    }
                    2 | 3 => {
                        let u = (format-1) as usize;
                        let v = 3-u;
                        yuv(a[x], src[u][y/2*stride[u]+x/2], src[v][y/2*stride[v]+x/2], full, hd)
                    }
                    4 | 5 => {
                        let j = x/2*4;
                        let k = (format-4) as usize;
                        yuv(a[2*x+k], a[j+1-k], a[j+3-k], full, hd)
                    }
                    _ => {
                        let pair = [a[2*x],a[2*x+1]];
                        let v = if format == 6 { u16::from_le_bytes(pair) } else { u16::from_be_bytes(pair) };
                        [(((v >> 11)*255 + 15)/31) as u8,
                         ((((v >> 5)&63)*255 + 31)/63) as u8, (((v&31)*255 + 15)/31) as u8]
                    }
                };
                if bgr { rgb.swap(0,2); }
                pixel.copy_from_slice(&rgb);
            }
        }
    });
    0
}

#[test]
fn limited_range_and_full_range() {
    assert_eq!(yuv(16,128,128,false,false), [0;3]);
    assert_eq!(yuv(235,128,128,false,true), [255;3]);
    assert_eq!(yuv(16,128,128,true,true), [16;3]);
}
