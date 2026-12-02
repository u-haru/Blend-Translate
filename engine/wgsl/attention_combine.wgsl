// Second pass of attention.wgsl when splits > 1: merges the per-split partials of each token,
//   out = sum_s exp(m_s - M) acc_s / sum_s exp(m_s - M) l_s,   M = max_s m_s
// (empty splits have l = 0 and get weight 0). One workgroup per (token, head); thread
// (dim pair d = tid % 64, split group g = tid / 64) sums splits g, g+4, g+8, ... loading 4 splits
// per step (a loop that waits on each load is latency bound), then the 4 groups are added up in
// workgroup memory. Same Params as attention.wgsl. splits <= 256.

struct Params {
    n: u32,
    splits: u32,
    window: u32,
    ring: u32,
    rows: u32,
    qkv_stride: u32,
    q_off: u32,
    out_stride: u32,
    out_off: u32,
    meta_off: u32,
    scale: f32,
    _pad: u32,
};

// OUT_F16: dst as f16 (pairs packed in u32; offsets and strides in halves)
#ifdef OUT_F16
@group(0) @binding(0) var<storage, read_write> dst: array<u32>;
#else
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
#endif
@group(0) @binding(1) var<storage, read_write> part: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> part_ml: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> P: Params;

var<workgroup> w_sh: array<f32, 256>;  // per split: max, then weight
var<workgroup> wl_sh: array<f32, 256>; // per split: weight * sum
var<workgroup> m_sh: f32;
var<workgroup> l_sh: f32;
var<workgroup> acc_sh: array<vec2<f32>, 192>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
    let wid = wg.x + wg.y * nwg.x;
    if (wid >= P.n * 16u) {
        return;
    }
    let t = wid / 16u;
    let h = wid % 16u;
    let S = P.splits;
    var ml = vec2<f32>(-3.0e38, 0.0);
    if (tid < S) {
        ml = part_ml[(t * S + tid) * 16u + h];
    }
    w_sh[tid] = select(-3.0e38, ml.x, ml.y > 0.0);
    workgroupBarrier();
    if (tid == 0u) {
        var mx = -3.0e38;
        for (var s = 0u; s < S; s++) {
            mx = max(mx, w_sh[s]);
        }
        m_sh = mx;
    }
    workgroupBarrier();
    let w = select(0.0, exp(ml.x - m_sh), ml.y > 0.0);
    w_sh[tid] = w;
    wl_sh[tid] = w * ml.y;
    workgroupBarrier();
    if (tid == 0u) {
        var l = 0.0;
        for (var s = 0u; s < S; s++) {
            l += wl_sh[s];
        }
        l_sh = l; // read after the barrier below
    }

    let d = tid & 63u;
    let g = tid >> 6u;
    var a = vec2<f32>(0.0);
    let last = S - 1u;
    for (var s = g; s < S; s += 16u) {
        let s1 = min(s + 4u, last);
        let s2 = min(s + 8u, last);
        let s3 = min(s + 12u, last);
        let x0 = part[((t * S + s) * 16u + h) * 64u + d];
        let x1 = part[((t * S + s1) * 16u + h) * 64u + d];
        let x2 = part[((t * S + s2) * 16u + h) * 64u + d];
        let x3 = part[((t * S + s3) * 16u + h) * 64u + d];
        a += w_sh[s] * x0;
        a += select(0.0, w_sh[s1], s + 4u < S) * x1;
        a += select(0.0, w_sh[s2], s + 8u < S) * x2;
        a += select(0.0, w_sh[s3], s + 12u < S) * x3;
    }
    if (g != 0u) {
        acc_sh[tid - 64u] = a;
    }
    workgroupBarrier();
    if (g == 0u) {
        a += acc_sh[d] + acc_sh[d + 64u] + acc_sh[d + 128u];
        let o = t * P.out_stride + P.out_off + h * 128u + 2u * d;
        let inv = 1.0 / l_sh;
#ifdef OUT_F16
        dst[o / 2u] = pack2x16float(clamp(a * inv, vec2<f32>(-65504.0), vec2<f32>(65504.0)));
#else
        dst[o] = a.x * inv;
        dst[o + 1u] = a.y * inv;
#endif
    }
}
