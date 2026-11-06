// Row argmax (ties -> lowest index; NaN never wins) in two passes:
//   default  one workgroup per (row, chunk of `chunk` values): best (value, index) -> scratch
//   PASS2    one workgroup per row: reduce the row's chunks -> out[out_off + r] (u32)
// Bindings are appended by kernels/argmax.ts.

struct Params {
    rows: u32,
    n: u32,
    in_off: u32,
    in_s: u32,
    out_off: u32,
    chunks: u32,  // per row
    chunk: u32,
    ninf: u32,    // bits of -inf (a const-expression may not be infinite)
};

#ifdef PASS2
const WG: u32 = 64u;
#else
const WG: u32 = 256u;
const PER: u32 = 16u; // chunk = 4096 (kernels/argmax.ts CHUNK)
#endif

var<workgroup> rv: array<f32, WG>;
var<workgroup> ri: array<u32, WG>;

// (v, i) beats (bv, bi)
fn better(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    return v > bv || (v == bv && i < bi);
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let w = wid.y * nwg.x + wid.x;
#ifdef PASS2
    if (w >= P.rows) {
        return;
    }
    let base = w * P.chunks;
    let count = P.chunks;
#else
    if (w >= P.rows * P.chunks) {
        return;
    }
    let r = w / P.chunks;
    let start = (w % P.chunks) * P.chunk;
    let count = min(P.chunk, P.n - start);
    let base = P.in_off + r * P.in_s + start;
#endif
    var bv = bitcast<f32>(P.ninf);
    var bi = 0xFFFFFFFFu;
    // each thread visits increasing indices, so a strict > keeps the lowest index of equal values
#ifdef PASS2
    for (var k = li; k < count; k += WG) {
        let v = bitcast<f32>(BUF_S[2u * (base + k)]);
        let i = BUF_S[2u * (base + k) + 1u];
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
#else
    // chunk = WG * PER: constant trip counts, so all PER loads are issued before the compares
    var vals: array<f32, PER>;
    for (var j = 0u; j < PER; j++) {
        vals[j] = bitcast<f32>(BUF_IN[base + min(li + j * WG, count - 1u)]);
    }
    for (var j = 0u; j < PER; j++) {
        let k = li + j * WG;
        if (k < count && vals[j] > bv) {
            bv = vals[j];
            bi = start + k;
        }
    }
#endif
    rv[li] = bv;
    ri[li] = bi;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (li < s && better(rv[li + s], ri[li + s], rv[li], ri[li])) {
            rv[li] = rv[li + s];
            ri[li] = ri[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
#ifdef PASS2
        BUF_OUT[P.out_off + w] = ri[0];
#else
        BUF_S[2u * w] = bitcast<u32>(rv[0]);
        BUF_S[2u * w + 1u] = ri[0];
#endif
    }
}
