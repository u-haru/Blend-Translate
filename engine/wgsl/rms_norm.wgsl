// RMS norm of rows: out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w.
// Row r = (token t = r / heads, head h = r % heads) at x_off + t * x_ts + h * x_hs (likewise out).
// DIM (row width) is a compile-time constant: TPR threads per row (power of two) each hold
// PER = ceil(DIM / TPR) values in registers, so all loads are issued at once. WG / TPR rows per
// workgroup. In place when x and out are the same buffer. OUT_F16: out is array<f16> (offsets and
// strides in halves; for the matmul that reads it, see Engine).
// Bindings (P and the buffers BUF_* map to) are appended by kernels/rms_norm.ts.

// SUBGROUPS: the row sums take subgroupAdd and one barrier instead of a log2(TPR)-step tree
// (subgroups must be no larger than TPR and made of consecutive invocations; checked by the engine).
#ifdef SUBGROUPS
enable subgroups;
#endif

struct Params {
    rows: u32,
    heads: u32,
    eps: f32,
    x_off: u32,
    x_ts: u32,
    x_hs: u32,
    o_off: u32,
    o_ts: u32,
    o_hs: u32,
    w_off: u32,
};

var<workgroup> red: array<f32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) li: u32,
#ifdef SUBGROUPS
        @builtin(subgroup_size) sg_size: u32,
        @builtin(subgroup_invocation_id) sg_id: u32,
#endif
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let sub = li / TPR;
    let lane = li % TPR;
    let r = (wid.y * nwg.x + wid.x) * (WG / TPR) + sub;
    let rr = min(r, P.rows - 1u);
    let t = rr / P.heads;
    let h = rr % P.heads;
    let xb = P.x_off + t * P.x_ts + h * P.x_hs;

    var v: array<f32, PER>;
    var s = 0.0;
    for (var j = 0u; j < PER; j++) {
        let i = lane + j * TPR;
        if (i < DIM) {
            v[j] = bitcast<f32>(BUF_X[xb + i]);
        }
    }
    for (var j = 0u; j < PER; j++) {
        if (lane + j * TPR < DIM) {
            s += v[j] * v[j];
        }
    }
#ifdef SUBGROUPS
    let ss = subgroupAdd(s);
    if (sg_id == 0u) {
        red[li / sg_size] = ss;
    }
    workgroupBarrier();
    var tot = 0.0;
    let per = TPR / sg_size;
    for (var k = 0u; k < per; k++) {
        tot += red[sub * per + k];
    }
    let scale = 1.0 / sqrt(tot / f32(DIM) + P.eps);
#else
    red[li] = s;
    workgroupBarrier();
    for (var k = TPR / 2u; k > 0u; k >>= 1u) {
        if (lane < k) {
            red[li] += red[li + k];
        }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(red[sub * TPR] / f32(DIM) + P.eps);
#endif

    if (r < P.rows) {
        let ob = P.o_off + t * P.o_ts + h * P.o_hs;
        for (var j = 0u; j < PER; j++) {
            let i = lane + j * TPR;
            if (i < DIM) {
#ifdef OUT_F16
                BUF_O[ob + i] = f16(clamp(v[j] * scale * bitcast<f32>(BUF_W[P.w_off + i]), -65504.0, 65504.0));
#else
                BUF_O[ob + i] = bitcast<u32>(v[j] * scale * bitcast<f32>(BUF_W[P.w_off + i]));
#endif
            }
        }
    }
}
