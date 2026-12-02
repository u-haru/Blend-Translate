// f32 activations -> f16 (two per u32) for mul_mat_vec_k.wgsl's F16 path: column c of the output
// at c * (k / 4) vec2<u32> (4 values each). Values beyond f16's range are clamped, not inf.
// One thread per 4 values; core WGSL only (pack2x16float).
// SWIGLU: the input is ffn_up's output (gate then up, k values each) and the values packed are
// silu(gate) * up, as in quantize_q8_1.wgsl.

struct Params {
    offset_src: u32, // in floats
    stride: u32,     // floats per column
    k: u32,          // values per column (multiple of 4)
    n: u32,          // columns
};

@group(0) @binding(0) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let per = params.k / 4u;
    let idx = gid.y * nwg.x * 64u + gid.x;
    if (idx >= per * params.n) {
        return;
    }
    let col = idx / per;
    let at = params.offset_src / 4u + col * (params.stride / 4u) + idx % per;
#ifdef SWIGLU
    let a = src[at];
    let v = clamp(a / (1.0 + exp(-a)) * src[at + per], vec4<f32>(-65504.0), vec4<f32>(65504.0));
#else
    let v = clamp(src[at], vec4<f32>(-65504.0), vec4<f32>(65504.0));
#endif
    dst[idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
