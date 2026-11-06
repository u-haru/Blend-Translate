// Post-norm residual: x[t] += y[t] / sqrt(mean(y[t]^2) + eps) * w, for `rows` tokens of DIM.
// NEXT: also h[t] = x_new[t] / sqrt(mean(x_new[t]^2) + eps) * w2 (the following pre-norm), fused.
// DIM is a compile-time constant; TPR threads per row each hold PER = ceil(DIM / TPR) values in
// registers. WG / TPR rows per workgroup. Bindings are appended by kernels/add_rms_norm.ts.

struct Params {
    rows: u32,
    eps: f32,
    x_off: u32,
    x_s: u32,
    y_off: u32,
    y_s: u32,
    w_off: u32,
    h_off: u32,
    h_s: u32,
    w2_off: u32,
};

var<workgroup> red: array<f32, WG>;

// Sum of v over the TPR threads of this row (all threads of the workgroup must call it).
fn row_sum(li: u32, v: f32) -> f32 {
    let lane = li % TPR;
    red[li] = v;
    workgroupBarrier();
    for (var k = TPR / 2u; k > 0u; k >>= 1u) {
        if (lane < k) {
            red[li] += red[li + k];
        }
        workgroupBarrier();
    }
    let s = red[li - lane];
    workgroupBarrier();
    return s;
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let lane = li % TPR;
    let r = (wid.y * nwg.x + wid.x) * (WG / TPR) + li / TPR;
    let ok = r < P.rows;
    let t = min(r, P.rows - 1u);
    let xb = P.x_off + t * P.x_s;
    let yb = P.y_off + t * P.y_s;

    var xv: array<f32, PER>;
    var yv: array<f32, PER>;
    for (var j = 0u; j < PER; j++) {
        let i = lane + j * TPR;
        if (i < DIM) {
            xv[j] = bitcast<f32>(BUF_X[xb + i]);
            yv[j] = bitcast<f32>(BUF_Y[yb + i]);
        }
    }
    var s = 0.0;
    for (var j = 0u; j < PER; j++) {
        if (lane + j * TPR < DIM) {
            s += yv[j] * yv[j];
        }
    }
    let scale = 1.0 / sqrt(row_sum(li, s) / f32(DIM) + P.eps);

    var s2 = 0.0;
    for (var j = 0u; j < PER; j++) {
        let i = lane + j * TPR;
        if (i < DIM) {
            xv[j] = xv[j] + yv[j] * scale * bitcast<f32>(BUF_W[P.w_off + i]);
            s2 += xv[j] * xv[j];
            if (ok) {
                BUF_X[xb + i] = bitcast<u32>(xv[j]);
            }
        }
    }
#ifdef NEXT
    let scale2 = 1.0 / sqrt(row_sum(li, s2) / f32(DIM) + P.eps);
    if (ok) {
        let hb = P.h_off + t * P.h_s;
        for (var j = 0u; j < PER; j++) {
            let i = lane + j * TPR;
            if (i < DIM) {
                BUF_H[hb + i] = bitcast<u32>(xv[j] * scale2 * bitcast<f32>(BUF_W2[P.w2_off + i]));
            }
        }
    }
#endif
}
