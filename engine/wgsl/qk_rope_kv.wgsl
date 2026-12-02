// One layer's attention input after attn_qkv, in one pass (rms_norm.wgsl + rope_neox.wgsl +
// kv_write.wgsl fused): per token, each of the 16 q heads and the k head gets its RMS norm (q_norm /
// k_norm weights) and NEOX RoPE with YaRN in place in the qkv buffer, and k (after both) and v are
// stored in the layer's KV cache as packed f16.
//
// qkv row of token t at t * stride: q heads at h * 128 (h < 16), k at 2048, v at 2176.
// Token t's (slot, pos) are tok[meta_off + 2t], tok[meta_off + 2t + 1]; its cache row is
// slot * rows + pos % ring (see kv_write.wgsl / attention.wgsl). RoPE: see rope_neox.wgsl (same
// frequency table and polynomials).
//
// One workgroup of 64 threads per (token, head) row, head 0..17 (17 = v, only stored); thread i
// holds the pair (i, i + 64). Core WGSL only.

struct Params {
    n: u32,        // tokens
    stride: u32,   // floats per qkv row
    ring: u32,
    rows: u32,     // cache rows per slot
    meta_off: u32, // in u32
    eps: f32,
    mscale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> wq: array<f32>;
@group(0) @binding(3) var<storage, read_write> wk: array<f32>;
@group(0) @binding(4) var<storage, read_write> freq: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> kc: array<u32>;
@group(0) @binding(6) var<storage, read_write> vc: array<u32>;
@group(0) @binding(7) var<uniform> P: Params;

const ROWS_PER_TOKEN: u32 = 18u;

var<workgroup> red: array<f32, 64>;
var<workgroup> kv: array<f32, 128>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let r = wid.y * nwg.x + wid.x;
    if (r >= P.n * ROWS_PER_TOKEN) {
        return;
    }
    let t = r / ROWS_PER_TOKEN;
    let h = r % ROWS_PER_TOKEN;
    let xb = t * P.stride + h * 128u;
    let slot = tok[P.meta_off + 2u * t];
    let pos = tok[P.meta_off + 2u * t + 1u];
    let dst = (slot * P.rows + pos % P.ring) * 64u + i;
    if (h == 17u) {
        vc[dst] = pack2x16float(vec2<f32>(qkv[xb + 2u * i], qkv[xb + 2u * i + 1u]));
        return;
    }

    // RMS norm over the head's 128 values
    let x0 = qkv[xb + i];
    let x1 = qkv[xb + i + 64u];
    red[i] = x0 * x0 + x1 * x1;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (i < k) {
            red[i] += red[i + k];
        }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(red[0] / 128.0 + P.eps);
    var n0: f32;
    var n1: f32;
    if (h < 16u) {
        n0 = x0 * scale * wq[i];
        n1 = x1 * scale * wq[i + 64u];
    } else {
        n0 = x0 * scale * wk[i];
        n1 = x1 * scale * wk[i + 64u];
    }

    // RoPE of pair i at pos (rope_neox.wgsl)
    let p = f32(pos);
    let f = freq[i];
    let turns = fract(fract(p * f.x) + fract(p * f.y) + p * f.z); // [0, 1)
    let quarters = turns * 4.0;
    let kq = round(quarters);
    let a = (quarters - kq) * 1.5707963267948966;
    let a2 = a * a;
    let sa = a * (1.0 + a2 * (-1.0 / 6.0 + a2 * (1.0 / 120.0 + a2 * (-1.0 / 5040.0 + a2 * (1.0 / 362880.0)))));
    let ca = 1.0 + a2 * (-0.5 + a2 * (1.0 / 24.0 + a2 * (-1.0 / 720.0 + a2 * (1.0 / 40320.0 + a2 * (-1.0 / 3628800.0)))));
    let q = u32(kq) & 3u;
    var sn = sa;
    var cs = ca;
    if (q == 1u) {
        sn = ca;
        cs = -sa;
    } else if (q == 2u) {
        sn = -sa;
        cs = -ca;
    } else if (q == 3u) {
        sn = -ca;
        cs = sa;
    }
    let c = cs * P.mscale;
    let s = sn * P.mscale;
    let y0 = n0 * c - n1 * s;
    let y1 = n0 * s + n1 * c;
    qkv[xb + i] = y0;
    qkv[xb + i + 64u] = y1;

    if (h == 16u) {
        // k: values (2i, 2i + 1) per thread for the packed cache row
        kv[i] = y0;
        kv[i + 64u] = y1;
        workgroupBarrier();
        kc[dst] = pack2x16float(vec2<f32>(kv[2u * i], kv[2u * i + 1u]));
    }
}
