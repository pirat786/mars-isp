use core::arch::aarch64::*;

struct Lut([uint8x16x4_t; 4]);

impl Lut {
    #[inline(always)]
    unsafe fn new(table: &[u8; 256]) -> Self {
        let p = table.as_ptr();
        unsafe {
            Self([
                vld1q_u8_x4(p),
                vld1q_u8_x4(p.add(64)),
                vld1q_u8_x4(p.add(128)),
                vld1q_u8_x4(p.add(192)),
            ])
        }
    }

    #[inline(always)]
    unsafe fn apply(&self, input: uint8x16_t) -> uint8x16_t {
        unsafe {
            let a = vqtbl4q_u8(self.0[0], input);
            let b = vqtbx4q_u8(a, self.0[1], vsubq_u8(input, vdupq_n_u8(64)));
            let c = vqtbx4q_u8(b, self.0[2], vsubq_u8(input, vdupq_n_u8(128)));
            vqtbx4q_u8(c, self.0[3], vsubq_u8(input, vdupq_n_u8(192)))
        }
    }
}

#[inline(always)]
unsafe fn color(r: int16x8_t, g: int16x8_t, b: int16x8_t, m: &[i16]) -> uint8x8_t {
    unsafe {
        let lo = vmull_n_s16(vget_low_s16(r), m[0]);
        let lo = vmlal_n_s16(lo, vget_low_s16(g), m[1]);
        let lo = vmlal_n_s16(lo, vget_low_s16(b), m[2]);
        let hi = vmull_high_n_s16(r, m[0]);
        let hi = vmlal_high_n_s16(hi, g, m[1]);
        let hi = vmlal_high_n_s16(hi, b, m[2]);
        vqmovun_s16(vcombine_s16(vrshrn_n_s32::<10>(lo), vrshrn_n_s32::<10>(hi)))
    }
}

#[inline(always)]
unsafe fn widen(input: uint8x16_t) -> (int16x8_t, int16x8_t) {
    unsafe {
        (
            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(input))),
            vreinterpretq_s16_u16(vmovl_high_u8(input)),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn apply(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: &[i16; 9],
    wb: &[[u8; 256]; 3],
    tone: &[u8; 256],
) -> usize {
    unsafe {
        let [red, green, blue] = wb.each_ref().map(|lut| Lut::new(lut));
        let tone = Lut::new(tone);
        let processed = pixels / 16 * 16;
        for i in (0..processed).step_by(16) {
            let input = vld3q_u8(src.add(i * 3));
            let (r0, r1) = widen(red.apply(input.0));
            let (g0, g1) = widen(green.apply(input.1));
            let (b0, b1) = widen(blue.apply(input.2));
            let [c0, c1, c2] = [0, 3, 6].map(|ch| {
                let m = &matrix[ch..ch + 3];
                tone.apply(vcombine_u8(color(r0, g0, b0, m), color(r1, g1, b1, m)))
            });
            vst3q_u8(dst.add(i * 3), uint8x16x3_t(c0, c1, c2));
        }
        processed
    }
}
