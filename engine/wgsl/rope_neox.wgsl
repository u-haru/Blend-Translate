// In-place NEOX RoPE (all 128 dims rotated: pairs (i, i + 64)) with ggml's YaRN, for rows of
// (token t, head h) at x_off + t * x_ts + h * x_hs; token t's position is pos[pos_off + t].
//
// kernels/rope_neox.ts folds YaRN into one frequency per pair (in turns per position, computed in
// f64): theta_i = pos * f_i * 2pi with f_i = base^(-2i/128) * (freq_scale * (1 - mix_i) + mix_i).
// f_i is stored as hi + mid + lo where hi and mid carry 8 significant bits each, so pos * hi and
// pos * mid are exact for pos < 2^16 and their fractions are taken before adding: the angle mod
// 2pi is accurate to ~1e-7 at any position (ggml's own f32 theta drifts by ~pos * 1e-7 rad).
// sin/cos are evaluated by polynomials on [-pi/4, pi/4] (WGSL only promises 2^-11 for sin/cos).
// One workgroup of 64 threads per row (thread = pair). Bindings appended by kernels/rope_neox.ts.

struct Params {
    rows: u32,
    heads: u32,
    x_off: u32,
    x_ts: u32,
    x_hs: u32,
    pos_off: u32,
    f_off: u32,
    mscale: f32,
};

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let r = wid.y * nwg.x + wid.x;
    if (r >= P.rows) {
        return;
    }
    let t = r / P.heads;
    let h = r % P.heads;
    let xb = P.x_off + t * P.x_ts + h * P.x_hs;
    let p = f32(BUF_POS[P.pos_off + t]);
    let fb = P.f_off + 4u * i;
    let fhi = bitcast<f32>(BUF_F[fb]);
    let fmid = bitcast<f32>(BUF_F[fb + 1u]);
    let flo = bitcast<f32>(BUF_F[fb + 2u]);
    let turns = fract(fract(p * fhi) + fract(p * fmid) + p * flo); // [0, 1)
    // quadrant k and the angle a in [-pi/4, pi/4] within it
    let quarters = turns * 4.0;
    let k = round(quarters);
    let a = (quarters - k) * 1.5707963267948966;
    let a2 = a * a;
    let sa = a * (1.0 + a2 * (-1.0 / 6.0 + a2 * (1.0 / 120.0 + a2 * (-1.0 / 5040.0 + a2 * (1.0 / 362880.0)))));
    let ca = 1.0 + a2 * (-0.5 + a2 * (1.0 / 24.0 + a2 * (-1.0 / 720.0 + a2 * (1.0 / 40320.0 + a2 * (-1.0 / 3628800.0)))));
    let q = u32(k) & 3u;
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
    let x0 = bitcast<f32>(BUF_X[xb + i]);
    let x1 = bitcast<f32>(BUF_X[xb + i + 64u]);
    BUF_X[xb + i] = bitcast<u32>(x0 * c - x1 * s);
    BUF_X[xb + i + 64u] = bitcast<u32>(x0 * s + x1 * c);
}
