//! Parallel baseline JPEG encoder (ITU-T T.81) with DRI/RST strips.
#[cfg(not(target_os = "android"))]
use core::ffi::{c_int, c_void};

#[cfg(not(target_os = "android"))]
pub type JpegVisitor = Option<unsafe extern "C" fn(data: *const u8, size: usize, context: *mut c_void)>;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUM_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHR_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

const DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUM_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHR_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const AC_LUM_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const AC_CHR_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

struct HuffTable {
    codes: [(u16, u8); 256],
}

fn build_huff_table(bits: &[u8; 16], vals: &[u8]) -> HuffTable {
    let mut codes = [(0u16, 0u8); 256];
    let mut code = 0u32;
    let mut idx = 0usize;
    for (len_idx, &count) in bits.iter().enumerate() {
        let len = (len_idx + 1) as u8;
        for _ in 0..count {
            let sym = vals[idx] as usize;
            codes[sym] = (code as u16, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    HuffTable { codes }
}

struct JpegTables {
    dc_lum: HuffTable,
    dc_chr: HuffTable,
    ac_lum: HuffTable,
    ac_chr: HuffTable,
    y_r: [f32; 256],
    y_g: [f32; 256],
    y_b: [f32; 256],
    cb_r: [f32; 256],
    cb_g: [f32; 256],
    cb_b: [f32; 256],
    cr_r: [f32; 256],
    cr_g: [f32; 256],
    cr_b: [f32; 256],
}

static JPEG_TABLES: std::sync::OnceLock<JpegTables> = std::sync::OnceLock::new();

fn tables() -> &'static JpegTables {
    JPEG_TABLES.get_or_init(|| {
        let mut y_r = [0.0f32; 256];
        let mut y_g = [0.0f32; 256];
        let mut y_b = [0.0f32; 256];
        let mut cb_r = [0.0f32; 256];
        let mut cb_g = [0.0f32; 256];
        let mut cb_b = [0.0f32; 256];
        let mut cr_r = [0.0f32; 256];
        let mut cr_g = [0.0f32; 256];
        let mut cr_b = [0.0f32; 256];
        for i in 0..256 {
            let v = i as f32;
            y_r[i] = 0.299 * v - 128.0;
            y_g[i] = 0.587 * v;
            y_b[i] = 0.114 * v;
            cb_r[i] = -0.16873589 * v;
            cb_g[i] = -0.33126411 * v;
            cb_b[i] = 0.5 * v;
            cr_r[i] = 0.5 * v;
            cr_g[i] = -0.41868759 * v;
            cr_b[i] = -0.08131241 * v;
        }
        JpegTables {
            dc_lum: build_huff_table(&DC_LUM_BITS, &DC_LUM_VALS),
            dc_chr: build_huff_table(&DC_CHR_BITS, &DC_CHR_VALS),
            ac_lum: build_huff_table(&AC_LUM_BITS, &AC_LUM_VALS),
            ac_chr: build_huff_table(&AC_CHR_BITS, &AC_CHR_VALS),
            y_r, y_g, y_b,
            cb_r, cb_g, cb_b,
            cr_r, cr_g, cr_b,
        }
    })
}

fn scaled_quant_table(base: &[u8; 64], quality: i32) -> ([u8; 64], [f32; 64]) {
    let q = quality.clamp(1, 100);
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut dqt = [0u8; 64];
    let mut inv_q = [0.0f32; 64];
    // AAN post-scaling factors
    const AAN_SCALE: [f32; 8] = [
        1.0, 1.387039845, 1.306562965, 1.175875602,
        1.0, 0.785694958, 0.541196100, 0.275899379,
    ];
    for (zi, &nat) in ZIGZAG.iter().enumerate() {
        let val = ((i32::from(base[nat]) * scale + 50) / 100).clamp(1, 255);
        dqt[zi] = val as u8;
    }
    for row in 0..8 {
        for col in 0..8 {
            let nat = row * 8 + col;
            let val = ((i32::from(base[nat]) * scale + 50) / 100).clamp(1, 255) as f32;
            inv_q[nat] = 1.0 / (val * 8.0 * AAN_SCALE[row] * AAN_SCALE[col]);
        }
    }
    (dqt, inv_q)
}

#[inline(always)]
fn fdct_aan(block: &mut [f32; 64], inv_q: &[f32; 64], coefs: &mut [i32; 64]) {
    const C4: f32 = 0.707106781;
    const C6: f32 = 0.382683433;
    const C2_MINUS_C6: f32 = 0.541196100;
    const C2_PLUS_C6: f32 = 1.306562965;
    const C3_AAN: f32 = 0.707106781;

    // Pass 1: rows
    for r in 0..8 {
        let i = r * 8;
        let tmp0 = block[i] + block[i + 7];
        let tmp7 = block[i] - block[i + 7];
        let tmp1 = block[i + 1] + block[i + 6];
        let tmp6 = block[i + 1] - block[i + 6];
        let tmp2 = block[i + 2] + block[i + 5];
        let tmp5 = block[i + 2] - block[i + 5];
        let tmp3 = block[i + 3] + block[i + 4];
        let tmp4 = block[i + 3] - block[i + 4];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        block[i] = tmp10 + tmp11;
        block[i + 4] = tmp10 - tmp11;

        let z1 = (tmp12 + tmp13) * C4;
        block[i + 2] = tmp13 + z1;
        block[i + 6] = tmp13 - z1;

        let tmp10 = tmp4 + tmp5;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;

        let z5 = (tmp10 - tmp12) * C6;
        let z2 = C2_MINUS_C6 * tmp10 + z5;
        let z4 = C2_PLUS_C6 * tmp12 + z5;
        let z3 = tmp11 * C3_AAN;

        let z11 = tmp7 + z3;
        let z13 = tmp7 - z3;

        block[i + 5] = z13 + z2;
        block[i + 3] = z13 - z2;
        block[i + 1] = z11 + z4;
        block[i + 7] = z11 - z4;
    }

    // Pass 2: columns
    for c in 0..8 {
        let tmp0 = block[c] + block[56 + c];
        let tmp7 = block[c] - block[56 + c];
        let tmp1 = block[8 + c] + block[48 + c];
        let tmp6 = block[8 + c] - block[48 + c];
        let tmp2 = block[16 + c] + block[40 + c];
        let tmp5 = block[16 + c] - block[40 + c];
        let tmp3 = block[24 + c] + block[32 + c];
        let tmp4 = block[24 + c] - block[32 + c];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        block[c] = tmp10 + tmp11;
        block[32 + c] = tmp10 - tmp11;

        let z1 = (tmp12 + tmp13) * C4;
        block[16 + c] = tmp13 + z1;
        block[48 + c] = tmp13 - z1;

        let tmp10 = tmp4 + tmp5;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;

        let z5 = (tmp10 - tmp12) * C6;
        let z2 = C2_MINUS_C6 * tmp10 + z5;
        let z4 = C2_PLUS_C6 * tmp12 + z5;
        let z3 = tmp11 * C3_AAN;

        let z11 = tmp7 + z3;
        let z13 = tmp7 - z3;

        block[40 + c] = z13 + z2;
        block[24 + c] = z13 - z2;
        block[8 + c] = z11 + z4;
        block[56 + c] = z11 - z4;
    }

    for i in 0..64 {
        let v = block[i] * inv_q[i];
        coefs[i] = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
    }
}

struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn put_bits(&mut self, code: u32, len: u32) {
        self.bit_buf = (self.bit_buf << len) | u64::from(code);
        self.bit_cnt += len;
        while self.bit_cnt >= 8 {
            self.bit_cnt -= 8;
            let byte = ((self.bit_buf >> self.bit_cnt) & 0xFF) as u8;
            self.buf.push(byte);
            if byte == 0xFF {
                self.buf.push(0x00);
            }
        }
    }

    fn flush_byte(&mut self) {
        if self.bit_cnt > 0 {
            let pad = 8 - self.bit_cnt;
            self.put_bits((1u32 << pad) - 1, pad);
        }
    }
}

#[inline(always)]
fn bit_size_and_val(v: i32) -> (u8, u32) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let nbits = (32 - abs_v.leading_zeros()) as u8;
    let bits = if v > 0 { abs_v } else { (abs_v ^ ((1u32 << nbits) - 1)) & ((1u32 << nbits) - 1) };
    (nbits, bits)
}

#[inline(always)]
fn encode_block(
    bw: &mut BitWriter,
    coefs: &[i32; 64],
    prev_dc: i32,
    dc_huff: &HuffTable,
    ac_huff: &HuffTable,
) -> i32 {
    let dc = coefs[0];
    let diff = dc - prev_dc;
    let (nbits, bits) = bit_size_and_val(diff);
    let (hcode, hlen) = dc_huff.codes[nbits as usize];
    bw.put_bits(u32::from(hcode), u32::from(hlen));
    if nbits > 0 {
        bw.put_bits(bits, u32::from(nbits));
    }

    let mut last_nz = 63usize;
    while last_nz > 0 && coefs[ZIGZAG[last_nz]] == 0 {
        last_nz -= 1;
    }

    let mut i = 1usize;
    while i <= last_nz {
        let mut zero_run = 0usize;
        while coefs[ZIGZAG[i]] == 0 {
            zero_run += 1;
            i += 1;
        }
        while zero_run >= 16 {
            let (zcode, zlen) = ac_huff.codes[0xF0];
            bw.put_bits(u32::from(zcode), u32::from(zlen));
            zero_run -= 16;
        }
        let val = coefs[ZIGZAG[i]];
        let (nb, b) = bit_size_and_val(val);
        let sym = ((zero_run as u8) << 4) | nb;
        let (acode, alen) = ac_huff.codes[sym as usize];
        bw.put_bits(u32::from(acode), u32::from(alen));
        bw.put_bits(b, u32::from(nb));
        i += 1;
    }
    if last_nz < 63 {
        let (eob_code, eob_len) = ac_huff.codes[0x00];
        bw.put_bits(u32::from(eob_code), u32::from(eob_len));
    }
    dc
}

fn encode_strip_444(
    src: &[u8],
    width: usize,
    height: usize,
    bgr: bool,
    mcu_y_start: usize,
    mcu_y_end: usize,
    inv_qy: &[f32; 64],
    inv_qc: &[f32; 64],
    tbl: &JpegTables,
) -> Vec<u8> {
    let mcus_x = width.div_ceil(8);
    let rows = mcu_y_end - mcu_y_start;
    let mut bw = BitWriter::with_capacity(rows * mcus_x * 24 + 256);
    let mut dc_y = 0i32;
    let mut dc_cb = 0i32;
    let mut dc_cr = 0i32;
    let mut by = [0.0f32; 64];
    let mut bcb = [0.0f32; 64];
    let mut bcr = [0.0f32; 64];
    let mut coefs = [0i32; 64];
    let stride = width * 3;
    let (r_off, b_off) = if bgr { (2, 0) } else { (0, 2) };

    for my in mcu_y_start..mcu_y_end {
        let py0 = my * 8;
        for mx in 0..mcus_x {
            let px0 = mx * 8;
            for dy in 0..8 {
                let sy = (py0 + dy).min(height - 1);
                let row_ptr = &src[sy * stride..];
                let dst_row = dy * 8;
                for dx in 0..8 {
                    let sx = (px0 + dx).min(width - 1) * 3;
                    let r = row_ptr[sx + r_off] as usize;
                    let g = row_ptr[sx + 1] as usize;
                    let b = row_ptr[sx + b_off] as usize;
                    by[dst_row + dx] = tbl.y_r[r] + tbl.y_g[g] + tbl.y_b[b];
                    bcb[dst_row + dx] = tbl.cb_r[r] + tbl.cb_g[g] + tbl.cb_b[b];
                    bcr[dst_row + dx] = tbl.cr_r[r] + tbl.cr_g[g] + tbl.cr_b[b];
                }
            }
            fdct_aan(&mut by, inv_qy, &mut coefs);
            dc_y = encode_block(&mut bw, &coefs, dc_y, &tbl.dc_lum, &tbl.ac_lum);
            fdct_aan(&mut bcb, inv_qc, &mut coefs);
            dc_cb = encode_block(&mut bw, &coefs, dc_cb, &tbl.dc_chr, &tbl.ac_chr);
            fdct_aan(&mut bcr, inv_qc, &mut coefs);
            dc_cr = encode_block(&mut bw, &coefs, dc_cr, &tbl.dc_chr, &tbl.ac_chr);
        }
    }
    bw.flush_byte();
    bw.buf
}

fn encode_strip_420(
    src: &[u8],
    width: usize,
    height: usize,
    bgr: bool,
    mcu_y_start: usize,
    mcu_y_end: usize,
    inv_qy: &[f32; 64],
    inv_qc: &[f32; 64],
    tbl: &JpegTables,
) -> Vec<u8> {
    let mcus_x = width.div_ceil(16);
    let rows = mcu_y_end - mcu_y_start;
    let mut bw = BitWriter::with_capacity(rows * mcus_x * 32 + 256);
    let mut dc_y = 0i32;
    let mut dc_cb = 0i32;
    let mut dc_cr = 0i32;
    let mut by = [[0.0f32; 64]; 4];
    let mut bcb = [0.0f32; 64];
    let mut bcr = [0.0f32; 64];
    let mut coefs = [0i32; 64];
    let stride = width * 3;
    let (r_off, b_off) = if bgr { (2, 0) } else { (0, 2) };

    for my in mcu_y_start..mcu_y_end {
        let py0 = my * 16;
        for mx in 0..mcus_x {
            let px0 = mx * 16;
            for cy in 0..8 {
                let sy0 = (py0 + cy * 2).min(height - 1);
                let sy1 = (py0 + cy * 2 + 1).min(height - 1);
                let r0 = &src[sy0 * stride..];
                let r1 = &src[sy1 * stride..];
                let qy = cy / 4;
                let ly = (cy & 3) * 2;
                for cx in 0..8 {
                    let sx0 = (px0 + cx * 2).min(width - 1) * 3;
                    let sx1 = (px0 + cx * 2 + 1).min(width - 1) * 3;
                    let qx = cx / 4;
                    let lx = (cx & 3) * 2;
                    let blk_idx = qy * 2 + qx;

                    let (r00, g00, b00) = (r0[sx0 + r_off] as usize, r0[sx0 + 1] as usize, r0[sx0 + b_off] as usize);
                    let (r01, g01, b01) = (r0[sx1 + r_off] as usize, r0[sx1 + 1] as usize, r0[sx1 + b_off] as usize);
                    let (r10, g10, b10) = (r1[sx0 + r_off] as usize, r1[sx0 + 1] as usize, r1[sx0 + b_off] as usize);
                    let (r11, g11, b11) = (r1[sx1 + r_off] as usize, r1[sx1 + 1] as usize, r1[sx1 + b_off] as usize);

                    let b_row0 = ly * 8 + lx;
                    let b_row1 = (ly + 1) * 8 + lx;
                    by[blk_idx][b_row0] = tbl.y_r[r00] + tbl.y_g[g00] + tbl.y_b[b00];
                    by[blk_idx][b_row0 + 1] = tbl.y_r[r01] + tbl.y_g[g01] + tbl.y_b[b01];
                    by[blk_idx][b_row1] = tbl.y_r[r10] + tbl.y_g[g10] + tbl.y_b[b10];
                    by[blk_idx][b_row1 + 1] = tbl.y_r[r11] + tbl.y_g[g11] + tbl.y_b[b11];

                    let c_idx = cy * 8 + cx;
                    bcb[c_idx] = 0.25 * (
                        (tbl.cb_r[r00] + tbl.cb_g[g00] + tbl.cb_b[b00])
                        + (tbl.cb_r[r01] + tbl.cb_g[g01] + tbl.cb_b[b01])
                        + (tbl.cb_r[r10] + tbl.cb_g[g10] + tbl.cb_b[b10])
                        + (tbl.cb_r[r11] + tbl.cb_g[g11] + tbl.cb_b[b11])
                    );
                    bcr[c_idx] = 0.25 * (
                        (tbl.cr_r[r00] + tbl.cr_g[g00] + tbl.cr_b[b00])
                        + (tbl.cr_r[r01] + tbl.cr_g[g01] + tbl.cr_b[b01])
                        + (tbl.cr_r[r10] + tbl.cr_g[g10] + tbl.cr_b[b10])
                        + (tbl.cr_r[r11] + tbl.cr_g[g11] + tbl.cr_b[b11])
                    );
                }
            }
            for blk in &mut by {
                fdct_aan(blk, inv_qy, &mut coefs);
                dc_y = encode_block(&mut bw, &coefs, dc_y, &tbl.dc_lum, &tbl.ac_lum);
            }
            fdct_aan(&mut bcb, inv_qc, &mut coefs);
            dc_cb = encode_block(&mut bw, &coefs, dc_cb, &tbl.dc_chr, &tbl.ac_chr);
            fdct_aan(&mut bcr, inv_qc, &mut coefs);
            dc_cr = encode_block(&mut bw, &coefs, dc_cr, &tbl.dc_chr, &tbl.ac_chr);
        }
    }
    bw.flush_byte();
    bw.buf
}

fn write_dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8; 16], vals: &[u8]) {
    let len = 2 + 1 + 16 + vals.len();
    out.extend_from_slice(&[0xFF, 0xC4, (len >> 8) as u8, len as u8, class_id]);
    out.extend_from_slice(bits);
    out.extend_from_slice(vals);
}

fn write_header(
    out: &mut Vec<u8>,
    width: usize,
    height: usize,
    dqt_y: &[u8; 64],
    dqt_c: &[u8; 64],
    full_chroma: bool,
    restart_interval: u16,
    dpi_x: u16,
    dpi_y: u16,
) {
    // SOI + APP0 (JFIF 1.01)
    let (units, x_dens, y_dens) = if dpi_x > 0 && dpi_y > 0 {
        (1u8, dpi_x.to_be_bytes(), dpi_y.to_be_bytes())
    } else {
        (0u8, 1u16.to_be_bytes(), 1u16.to_be_bytes())
    };
    out.extend_from_slice(&[
        0xFF, 0xD8,
        0xFF, 0xE0, 0x00, 0x10,
        b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, units,
        x_dens[0], x_dens[1], y_dens[0], y_dens[1], 0x00, 0x00,
    ]);
    // DQT Y (id 0) and C (id 1)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    out.extend_from_slice(dqt_y);
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x01]);
    out.extend_from_slice(dqt_c);
    // SOF0
    let y_hv = if full_chroma { 0x11 } else { 0x22 };
    out.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 17, 8,
        (height >> 8) as u8, height as u8,
        (width >> 8) as u8, width as u8,
        3,
        1, y_hv, 0,
        2, 0x11, 1,
        3, 0x11, 1,
    ]);
    // DHT
    write_dht(out, 0x00, &DC_LUM_BITS, &DC_LUM_VALS);
    write_dht(out, 0x10, &AC_LUM_BITS, &AC_LUM_VALS);
    write_dht(out, 0x01, &DC_CHR_BITS, &DC_CHR_VALS);
    write_dht(out, 0x11, &AC_CHR_BITS, &AC_CHR_VALS);
    // DRI
    if restart_interval > 0 {
        out.extend_from_slice(&[
            0xFF, 0xDD, 0x00, 0x04,
            (restart_interval >> 8) as u8, restart_interval as u8,
        ]);
    }
    // SOS
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3,
        1, 0x00,
        2, 0x11,
        3, 0x11,
        0x00, 0x3F, 0x00,
    ]);
}

pub(crate) fn encode_jpeg_parallel_with_dpi(
    src: &[u8],
    width: usize,
    height: usize,
    quality: i32,
    bgr: bool,
    full_chroma: bool,
    dpi_x: u16,
    dpi_y: u16,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return None;
    }
    let expected = width.checked_mul(height)?.checked_mul(3)?;
    if src.len() < expected {
        return None;
    }
    let tbl = tables();
    let (dqt_y, inv_qy) = scaled_quant_table(&STD_LUM_Q, quality);
    let (dqt_c, inv_qc) = scaled_quant_table(&STD_CHR_Q, quality);

    let mcu_w = if full_chroma { 8 } else { 16 };
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_w);
    let mut n_threads = crate::parallel_threads(mcus_y * mcu_w, width * height, 262_144).min(mcus_y);
    let mut strip_mcu_rows = mcus_y.div_ceil(n_threads.max(1));
    if n_threads > 1 && strip_mcu_rows * mcus_x > 65535 {
        n_threads = 1;
        strip_mcu_rows = mcus_y;
    }
    let restart_interval = if n_threads > 1 {
        (strip_mcu_rows * mcus_x) as u16
    } else {
        0
    };

    let strips: Vec<Vec<u8>> = if n_threads > 1 {
        let actual_tasks = mcus_y.div_ceil(strip_mcu_rows);
        let slots: Vec<std::sync::Mutex<Vec<u8>>> =
            (0..actual_tasks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        crate::parallel_for(actual_tasks, n_threads, |t| {
            let y0 = t * strip_mcu_rows;
            let y1 = (y0 + strip_mcu_rows).min(mcus_y);
            let s = if full_chroma {
                encode_strip_444(src, width, height, bgr, y0, y1, &inv_qy, &inv_qc, tbl)
            } else {
                encode_strip_420(src, width, height, bgr, y0, y1, &inv_qy, &inv_qc, tbl)
            };
            if let Ok(mut g) = slots[t].lock() {
                *g = s;
            }
        });
        slots.into_iter().map(|m| m.into_inner().unwrap_or_default()).collect()
    } else if full_chroma {
        vec![encode_strip_444(src, width, height, bgr, 0, mcus_y, &inv_qy, &inv_qc, tbl)]
    } else {
        vec![encode_strip_420(src, width, height, bgr, 0, mcus_y, &inv_qy, &inv_qc, tbl)]
    };

    let total_payload: usize = strips.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(700 + total_payload + strips.len() * 2);
    write_header(&mut out, width, height, &dqt_y, &dqt_c, full_chroma, restart_interval, dpi_x, dpi_y);
    for (idx, strip) in strips.iter().enumerate() {
        if idx > 0 {
            out.push(0xFF);
            out.push(0xD0 + ((idx - 1) & 7) as u8);
        }
        out.extend_from_slice(strip);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    Some(out)
}

#[allow(dead_code)]
pub(crate) fn encode_jpeg_parallel(
    src: &[u8],
    width: usize,
    height: usize,
    quality: i32,
    bgr: bool,
    full_chroma: bool,
) -> Option<Vec<u8>> {
    encode_jpeg_parallel_with_dpi(src, width, height, quality, bgr, full_chroma, 0, 0)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_jpeg_v1(
    src: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    bgr: c_int,
    full_chroma: c_int,
    visitor: JpegVisitor,
    context: *mut c_void,
) -> c_int {
    unsafe { mars_isp_encode_jpeg_v2(src, width, height, quality, bgr, full_chroma, 0, 0, visitor, context) }
}

/// Encode RGB8/BGR8 to JPEG with optional JFIF DPI metadata.
///
/// # Safety
/// `src` must be valid for `width * height * 3` bytes.
#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_encode_jpeg_v2(
    src: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    bgr: c_int,
    full_chroma: c_int,
    dpi_x: u16,
    dpi_y: u16,
    visitor: JpegVisitor,
    context: *mut c_void,
) -> c_int {
    let Some(visit) = visitor else { return -3 };
    if src.is_null() || width <= 0 || height <= 0 || !(1..=100).contains(&quality) {
        return -3;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(bytes) = w.checked_mul(h).and_then(|p| p.checked_mul(3)) else {
        return -3;
    };
    let slice = unsafe { core::slice::from_raw_parts(src, bytes) };
    let Some(jpeg) = encode_jpeg_parallel_with_dpi(slice, w, h, quality, bgr != 0, full_chroma != 0, dpi_x, dpi_y) else {
        return -5;
    };
    unsafe { visit(jpeg.as_ptr(), jpeg.len(), context) };
    0
}

/// Encode RGB8/BGR8 to JPEG and write directly to a UTF-8 file path.
///
/// # Safety
/// `path_utf8` must be valid for `path_len` bytes, and `src` must be valid for `width * height * 3` bytes.
#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_save_jpeg_v1(
    path_utf8: *const u8,
    path_len: usize,
    src: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    bgr: c_int,
    full_chroma: c_int,
    dpi_x: u16,
    dpi_y: u16,
) -> c_int {
    if path_utf8.is_null() || path_len == 0 || path_len > isize::MAX as usize || src.is_null() || width <= 0 || height <= 0 || !(1..=100).contains(&quality) {
        return -3;
    }
    let path_slice = unsafe { core::slice::from_raw_parts(path_utf8, path_len) };
    let Ok(path_str) = core::str::from_utf8(path_slice) else {
        return -3;
    };
    let w = width as usize;
    let h = height as usize;
    let Some(bytes) = w.checked_mul(h).and_then(|p| p.checked_mul(3)) else {
        return -3;
    };
    let slice = unsafe { core::slice::from_raw_parts(src, bytes) };
    let Some(jpeg) = encode_jpeg_parallel_with_dpi(slice, w, h, quality, bgr != 0, full_chroma != 0, dpi_x, dpi_y) else {
        return -5;
    };
    let Ok(file) = std::fs::File::create(std::path::Path::new(path_str)) else {
        return -4;
    };
    let mut writer = std::io::BufWriter::new(file);
    if std::io::Write::write_all(&mut writer, &jpeg).is_err() || std::io::Write::flush(&mut writer).is_err() {
        return -4;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_soi_eoi_for_420_and_444() {
        let (w, h) = (73, 51);
        let mut src = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                src[i] = ((x * 3) & 255) as u8;
                src[i + 1] = ((y * 5) & 255) as u8;
                src[i + 2] = (((x + y) * 2) & 255) as u8;
            }
        }
        for full_chroma in [false, true] {
            for bgr in [false, true] {
                let out = encode_jpeg_parallel(&src, w, h, 90, bgr, full_chroma).expect("jpeg");
                assert_eq!(&out[..2], &[0xFF, 0xD8]);
                assert_eq!(&out[out.len() - 2..], &[0xFF, 0xD9]);
                assert!(out.len() > 200);
            }
        }
        let src_dpi = vec![120u8; 16 * 16 * 3];
        let out_dpi = encode_jpeg_parallel_with_dpi(&src_dpi, 16, 16, 85, false, false, 300, 300).expect("jpeg dpi");
        assert_eq!(out_dpi[13], 1); // JFIF units = DPI
        assert_eq!(u16::from_be_bytes([out_dpi[14], out_dpi[15]]), 300);
    }
}
