// SwiGLU: g[t][i] = silu(u[t][i]) * u[t][ff + i] (gate = first half of each token's u row).
// One thread per output element. OUT_F16: g is array<f16> (offset and stride in halves).
// Bindings are appended by kernels/swiglu.ts.

struct Params {
    total: u32, // n * ff
    ff: u32,
    u_off: u32,
    u_s: u32,
    g_off: u32,
    g_s: u32,
};

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = (wid.y * nwg.x + wid.x) * 128u + li;
    if (e >= P.total) {
        return;
    }
    let t = e / P.ff;
    let i = e % P.ff;
    let ub = P.u_off + t * P.u_s + i;
    let a = bitcast<f32>(BUF_U[ub]);
    let b = bitcast<f32>(BUF_U[ub + P.ff]);
    // ggml: x / (1 + exp(-x)); exp overflow for x < -88 gives x / inf = -0
#ifdef OUT_F16
    BUF_G[P.g_off + t * P.g_s + i] = f16(clamp(a / (1.0 + exp(-a)) * b, -65504.0, 65504.0));
#else
    BUF_G[P.g_off + t * P.g_s + i] = bitcast<u32>(a / (1.0 + exp(-a)) * b);
#endif
}
