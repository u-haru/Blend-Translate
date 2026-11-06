// Stores the k and v of n tokens into one layer's KV cache as packed f16 (pack2x16float, two
// halves per u32, 64 u32 per 128-dim vector).
//
// Token t's (slot, pos) are tok[meta_off + 2t], tok[meta_off + 2t + 1]. Its k (128 f32) is at
// src[t * stride + k_off], v at src[t * stride + v_off]. The cache row is
//   slot * rows + pos % ring
// (full layers: ring = rows = ctx; window layers: a ring of `ring` >= 2048 rows, see attention.wgsl
// for why prefill needs ring >= 2047 + chunk). K and V caches are separate buffers, same layout.
//
// One thread per u32 of the output (64 per token and vector); workgroups of 64 = one token.

struct Params {
    n: u32,
    stride: u32,   // floats per token row of src
    k_off: u32,    // float offset of k in a row
    v_off: u32,    // float offset of v in a row
    ring: u32,
    rows: u32,     // rows per slot
    meta_off: u32, // in u32
    _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) i: u32) {
    let t = wg.x + wg.y * nwg.x;
    if (t >= P.n) {
        return;
    }
    let slot = tok[P.meta_off + 2u * t];
    let pos = tok[P.meta_off + 2u * t + 1u];
    let dst = (slot * P.rows + pos % P.ring) * 64u + i;
    let kb = t * P.stride + P.k_off + 2u * i;
    let vb = t * P.stride + P.v_off + 2u * i;
    kc[dst] = pack2x16float(vec2<f32>(src[kb], src[kb + 1u]));
    vc[dst] = pack2x16float(vec2<f32>(src[vb], src[vb + 1u]));
}
