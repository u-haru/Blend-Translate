// f32 activations -> q8_1 blocks for mul_mat_vec_k.wgsl's DP4A path, same math as ggml's
// quantize_q8.wgsl: per 32 values d = amax / 127, q = round(x / d), stored [f16 d, f16 d*sum(q)]
// then 32 x i8 (9 words per block). One thread per block; no subgroups, no f16 types.
// SWIGLU: the input is ffn_up's output, gate then up (k values each, the stride covering both), and
// the values quantized are silu(gate) * up (swiglu.wgsl's math), so no separate SwiGLU pass runs.

requires packed_4x8_integer_dot_product;

struct Params {
    offset_src: u32, // in floats
    stride: u32,     // floats per column
    k: u32,          // values per column (multiple of 32)
    n: u32,          // columns
};

@group(0) @binding(0) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let blocks = params.k / 32u;
    let idx = gid.y * nwg.x * 64u + gid.x; // block index over all columns
    if (idx >= blocks * params.n) {
        return;
    }
    let col = idx / blocks;
    let b = idx % blocks;
    let base = params.offset_src / 4u + col * (params.stride / 4u) + b * 8u;
    var x: array<vec4<f32>, 8>;
    for (var i = 0u; i < 8u; i++) {
#ifdef SWIGLU
        let a = src[base + i];
        x[i] = a / (1.0 + exp(-a)) * src[base + i + params.k / 4u];
#else
        x[i] = src[base + i];
#endif
    }
    var amax = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let v = abs(x[i]);
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    let d = amax / 127.0;
    let id = select(0.0, 1.0 / d, d > 0.0);
    var sum = 0;
    for (var i = 0u; i < 8u; i++) {
        let q = pack4xI8(vec4<i32>(round(x[i] * id)));
        dst[idx * 9u + 1u + i] = q;
        sum += dot4I8Packed(q, 0x01010101u);
    }
    dst[idx * 9u] = pack2x16float(vec2<f32>(d, d * f32(sum)));
}
