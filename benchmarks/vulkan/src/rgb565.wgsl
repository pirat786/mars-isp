@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

fn rgb(p: u32) -> u32 {
    let r = (((p >> 11u) & 31u) * 255u + 15u) / 31u;
    let g = (((p >> 5u) & 63u) * 255u + 31u) / 63u;
    let b = ((p & 31u) * 255u + 15u) / 31u;
    return r | (g << 8u) | (b << 16u);
}

// Four pixels per invocation so no two threads write the same packed word.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let x = src[2u*i];
    let y = src[2u*i+1u];
    let a = rgb(x);
    let b = rgb(x >> 16u);
    let c = rgb(y);
    let d = rgb(y >> 16u);
    dst[3u*i] = a | (b << 24u);
    dst[3u*i+1u] = (b >> 8u) | (c << 16u);
    dst[3u*i+2u] = (c >> 16u) | (d << 8u);
}
