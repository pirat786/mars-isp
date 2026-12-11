// A lane is a sample, so horizontal neighbours are ch samples apart.
// Blocks may end inside an RGB pixel. The scalar tail resumes at that sample.
macro_rules! median_row {
    ($name:ident, $feature:literal, $ty:ty, $lanes:literal, $arch:ident,
     $load:ident, $store:ident, $min:ident, $max:ident) => {
        #[target_feature(enable = $feature)]
        pub(crate) unsafe fn $name(rows: [&[$ty]; 3], dst: &mut [$ty], ch: usize) -> usize {
            use core::arch::$arch::*;
            let [a, b, c] = rows;
            let mut x = ch;
            let end = dst.len() - ch;
            if end < ch + $lanes {
                return x;
            }
            while x < end {
                // Overlap the last block instead of filtering up to 31
                // samples individually. Source and destination are disjoint.
                x = x.min(end - $lanes);
                // All rows have dst.len() samples, including both neighbours.
                unsafe {
                    let load = |row: &[$ty], i| $load(row.as_ptr().add(i).cast());
                    let v = crate::median9_by(
                        [
                            load(a, x - ch), load(a, x), load(a, x + ch),
                            load(b, x - ch), load(b, x), load(b, x + ch),
                            load(c, x - ch), load(c, x), load(c, x + ch),
                        ],
                        |a, b| $min(a, b),
                        |a, b| $max(a, b),
                    );
                    $store(dst.as_mut_ptr().add(x).cast(), v);
                }
                x += $lanes;
            }
            x
        }
    };
}

#[cfg(target_arch = "x86_64")]
median_row!(median8_avx2, "avx2", u8, 32, x86_64,
    _mm256_loadu_si256, _mm256_storeu_si256, _mm256_min_epu8, _mm256_max_epu8);
#[cfg(target_arch = "x86_64")]
median_row!(median16_avx2, "avx2", u16, 16, x86_64,
    _mm256_loadu_si256, _mm256_storeu_si256, _mm256_min_epu16, _mm256_max_epu16);
#[cfg(target_arch = "aarch64")]
median_row!(median8_neon, "neon", u8, 16, aarch64, vld1q_u8, vst1q_u8, vminq_u8, vmaxq_u8);
#[cfg(target_arch = "aarch64")]
median_row!(median16_neon, "neon", u16, 8, aarch64, vld1q_u16, vst1q_u16, vminq_u16, vmaxq_u16);

#[cfg(target_arch = "x86_64")]
median_row!(median_f32_avx2, "avx2", f32, 8, x86_64,
    _mm256_loadu_ps, _mm256_storeu_ps, _mm256_min_ps, _mm256_max_ps);
#[cfg(target_arch = "aarch64")]
median_row!(median_f32_neon, "neon", f32, 4, aarch64, vld1q_f32, vst1q_f32, vminq_f32, vmaxq_f32);
