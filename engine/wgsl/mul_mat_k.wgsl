// Matrix (Q4_K / Q6_K, ggml block layout) × many activation columns (prompt tokens): a tiled
// GEMM for when the matvec (mul_mat_vec_k.wgsl, groups of 8 columns) would dequantize every
// weight again for each group of 8 columns.
//
// A workgroup of 128 threads computes a tile of TM = 64 output rows × TN (32 or 64) columns. It
// walks K in chunks of KC = 32 values (one Q4_K sub-block / one Q6_K quadrant of a half): the 64
// rows' 32 weights are dequantized once into workgroup memory (ws, [row][k]), the TN columns' 32
// inputs loaded next to them (xs, [col][k]), and each thread accumulates 4 rows × TN / 8 columns
// as 4-value dot products.
//
// Workgroup memory is only written as whole vec4s, one writer each (writing single components of a
// shared vec4 from different threads races on some GPUs: Metal turns it into a read-modify-write
// of the vector). Rows of ws / xs are padded to 9 vec4s and a thread's rows / columns are 16 / 8
// apart, so the threads of a subgroup read different banks.
//
// Defines: Q4_K or Q6_K; F16: the input is f16 (two per u32; offsets and strides in halves),
// else f32; HALF (needs shader-f16): tiles in f16 and f16 products, 8 at a time before they are
// added to the f32 sums (GPUs with fast f16 math); TN64 (with HALF only): 64 columns per tile, else
// 32. Workgroup memory: (64 + TN) × 9 vec4s (9 KiB f16 TN64, 13.5 KiB f32 TN32).

#ifdef HALF
enable f16;
alias S = f16;
// Two halves packed in a u32 (low first). Firefox's WGSL compiler (naga) gets bitcasts to f16
// vectors wrong (wrong type, or wrong values), so there (NAGA) they go through f32.
fn h2(u: u32) -> vec2<f16> {
#ifdef NAGA
    return vec2<f16>(unpack2x16float(u));
#else
    return bitcast<vec2<f16>>(u);
#endif
}
fn h4u(v: vec2<u32>) -> vec4<f16> {
    return vec4<f16>(h2(v.x), h2(v.y));
}

#else
alias S = f32;
#endif

struct Params {
    offset_src1: u32, // in values
    stride_src1: u32, // values per input column
    offset_dst: u32,  // in floats
    m: u32,           // output rows (of this weight chunk)
    n: u32,           // columns
    k: u32,           // inner dimension (multiple of 256)
    stride_01: u32,   // blocks per weight row
    dst_stride: u32,  // floats between output columns
};

@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
#ifdef F16
@group(0) @binding(1) var<storage, read_write> src1: array<vec2<u32>>; // 4 halves each
#else
@group(0) @binding(1) var<storage, read_write> src1: array<vec4<f32>>;
#endif
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const TM: u32 = 64u;
#ifdef TN64
const TN: u32 = 64u;
#else
const TN: u32 = 32u;
#endif
const KC: u32 = 32u;
const RS: u32 = KC / 4u + 1u; // vec4s per padded row of ws / xs
const XV: u32 = TN / 16u;     // vec4s of input each thread loads per chunk

var<workgroup> ws: array<vec4<S>, TM * RS>; // [row][k / 4]
var<workgroup> xs: array<vec4<S>, TN * RS>; // [col][k / 4]

// 4 bytes of w, each shifted right by `shift` and masked, as floats.
fn bytes4(w: u32, shift: u32, mask: u32) -> vec4<f32> {
    return vec4<f32>(f32((w >> shift) & mask), f32((w >> (8u + shift)) & mask),
                     f32((w >> (16u + shift)) & mask), f32((w >> (24u + shift)) & mask));
}

#ifdef Q4_K
const BLOCK_WORDS: u32 = 36u; // 144 bytes

fn sbyte(s0: u32, s1: u32, s2: u32, i: u32) -> u32 {
    let w = select(select(s2, s1, i < 8u), s0, i < 4u);
    return (w >> (8u * (i & 3u))) & 0xFFu;
}

// ggml get_scale_min_k4: 6-bit scale and min of sub-block j (0..7).
fn scale_min(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(sbyte(s0, s1, s2, j) & 63u), f32(sbyte(s0, s1, s2, j + 4u) & 63u));
    }
    let hi = sbyte(s0, s1, s2, j + 4u);
    let sc = (hi & 15u) | ((sbyte(s0, s1, s2, j - 4u) >> 6u) << 4u);
    let mn = (hi >> 4u) | ((sbyte(s0, s1, s2, j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(mn));
}

// Values 16 * hf .. 16 * hf + 15 of chunk kc (sub-block kc % 8 of block kc / 8) of a row, as
// four vec4.
fn dequant(row: u32, kc: u32, hf: u32) -> array<vec4<f32>, 4> {
    let bw = (row * params.stride_01 + kc / 8u) * BLOCK_WORDS;
    let s = kc % 8u;
    let dm = unpack2x16float(src0[bw]);
    let sm = scale_min(src0[bw + 1u], src0[bw + 2u], src0[bw + 3u], s);
    let d = dm.x * sm.x;
    let mn = dm.y * sm.y;
    // group s / 2 holds sub-blocks s (low nibbles) and s + 1 (high nibbles)
    let qw = bw + 4u + 8u * (s / 2u) + 4u * hf;
    let sh = 4u * (s & 1u);
    var out: array<vec4<f32>, 4>;
    for (var i = 0u; i < 4u; i++) {
        out[i] = bytes4(src0[qw + i], sh, 15u) * d - mn;
    }
    return out;
}
#endif

#ifdef Q6_K
const BLOCK_BYTES: u32 = 210u;

// 32-bit word at a 2-byte aligned byte offset.
fn word_at(byte_off: u32) -> u32 {
    let i = byte_off >> 2u;
    if ((byte_off & 3u) == 0u) {
        return src0[i];
    }
    return (src0[i] >> 16u) | (src0[i + 1u] << 16u);
}

// Chunk kc = quadrant q of half h of block kc / 8 (values 32q..32q+31 of that half): value l has
// 4 low bits in ql[64h + 32(q & 1) + l] (low nibble for q < 2, else high), 2 high bits at bits
// 2q, 2q+1 of qh[32h + l], and the scale of byte 8h + 2q + l / 16. Values 16 * hf .. + 15.
fn dequant(row: u32, kc: u32, hf: u32) -> array<vec4<f32>, 4> {
    let blk = (row * params.stride_01 + kc / 8u) * BLOCK_BYTES;
    let h = (kc % 8u) / 4u;
    let q = kc % 4u;
    let d = unpack2x16float(word_at(blk + 208u)).x;
    let sb = word_at(blk + 192u + 8u * h + 2u * q); // scale bytes 2q + hf (low half-word)
    let sc = f32(bitcast<i32>(sb << (24u - 8u * hf)) >> 24u) * d;
    let ql = blk + 64u * h + 32u * (q & 1u) + 16u * hf;
    let qh = blk + 128u + 32u * h + 16u * hf;
    let lsh = 4u * (q >> 1u);
    var out: array<vec4<f32>, 4>;
    for (var i = 0u; i < 4u; i++) {
        let lo = bytes4(word_at(ql + 4u * i), lsh, 15u);
        let hi = bytes4(word_at(qh + 4u * i), 2u * q, 3u);
        out[i] = (lo + 16.0 * hi - 32.0) * sc;
    }
    return out;
}
#endif

// 4 input values of column c (< n) at k (multiple of 4).
fn load_x(c: u32, k: u32) -> vec4<S> {
    let at = (params.offset_src1 + c * params.stride_src1 + k) / 4u;
#ifdef F16
    let w = src1[at];
#ifdef HALF
    return h4u(w);
#else
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
#endif
#else
#ifdef HALF
    return vec4<f16>(clamp(src1[at], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
#else
    return src1[at];
#endif
#endif
}

// Column c of rows r, r + 16, r + 32, r + 48 (component j of s0..s3).
fn store(c: u32, j: u32, r: u32, s0: vec4<f32>, s1: vec4<f32>, s2: vec4<f32>, s3: vec4<f32>) {
    if (c >= params.n) {
        return;
    }
    let o = params.offset_dst + c * params.dst_stride + r;
    if (r < params.m) {
        dst[o] = s0[j];
    }
    if (r + 16u < params.m) {
        dst[o + 16u] = s1[j];
    }
    if (r + 32u < params.m) {
        dst[o + 32u] = s2[j];
    }
    if (r + 48u < params.m) {
        dst[o + 48u] = s3[j];
    }
}

// sJ += (wJ · x0, wJ · x1, wJ · x2, wJ · x3): 4 rows × 4 columns of 4-value dot products.
struct Acc { s0: vec4<f32>, s1: vec4<f32>, s2: vec4<f32>, s3: vec4<f32> };

fn dots(w: vec4<S>, x0: vec4<S>, x1: vec4<S>, x2: vec4<S>, x3: vec4<S>) -> vec4<S> {
    return vec4<S>(dot(w, x0), dot(w, x1), dot(w, x2), dot(w, x3));
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let row0 = wid.x * TM;
    let col0 = wid.y * TN;
    // compute: rows rg + 16i, columns cg + 8j (and 32 + cg + 8j with TN64)
    let rg = li % 16u;
    let cg = li / 16u;
    // weight loader: values 16 lh .. 16 lh + 15 of row lr
    let lr = li >> 1u;
    let lh = li & 1u;
    let wrow = min(row0 + lr, params.m - 1u);
    // input loader: vec4s XV xq .. of column xc (zeros past n)
    let xc = li / (8u / XV);
    let xq = (li % (8u / XV)) * XV;
    let xok = col0 + xc < params.n;

    var a: Acc;
    var b: Acc;
    let chunks = params.k / KC;
    for (var kc = 0u; kc < chunks; kc++) {
        let wv = dequant(wrow, kc, lh);
        for (var i = 0u; i < 4u; i++) {
            ws[lr * RS + 4u * lh + i] = vec4<S>(wv[i]);
        }
        for (var i = 0u; i < XV; i++) {
            var v = vec4<S>(0.0);
            if (xok) {
                v = load_x(col0 + xc, kc * KC + 4u * (xq + i));
            }
            xs[xc * RS + xq + i] = v;
        }
        workgroupBarrier();
#ifdef HALF
        // two k4 steps (8 products per sum) in f16, then into the f32 sums
        for (var k0 = 0u; k0 < KC / 4u; k0 += 2u) {
            var p0 = vec4<f16>(0.0h);
            var p1 = vec4<f16>(0.0h);
            var p2 = vec4<f16>(0.0h);
            var p3 = vec4<f16>(0.0h);
            var q0 = vec4<f16>(0.0h);
            var q1 = vec4<f16>(0.0h);
            var q2 = vec4<f16>(0.0h);
            var q3 = vec4<f16>(0.0h);
            for (var k4 = k0; k4 < k0 + 2u; k4++) {
                let x0 = xs[cg * RS + k4];
                let x1 = xs[(cg + 8u) * RS + k4];
                let x2 = xs[(cg + 16u) * RS + k4];
                let x3 = xs[(cg + 24u) * RS + k4];
#ifdef TN64
                let y0 = xs[(cg + 32u) * RS + k4];
                let y1 = xs[(cg + 40u) * RS + k4];
                let y2 = xs[(cg + 48u) * RS + k4];
                let y3 = xs[(cg + 56u) * RS + k4];
#endif
                let w0 = ws[rg * RS + k4];
                let w1 = ws[(rg + 16u) * RS + k4];
                let w2 = ws[(rg + 32u) * RS + k4];
                let w3 = ws[(rg + 48u) * RS + k4];
                p0 += dots(w0, x0, x1, x2, x3);
                p1 += dots(w1, x0, x1, x2, x3);
                p2 += dots(w2, x0, x1, x2, x3);
                p3 += dots(w3, x0, x1, x2, x3);
#ifdef TN64
                q0 += dots(w0, y0, y1, y2, y3);
                q1 += dots(w1, y0, y1, y2, y3);
                q2 += dots(w2, y0, y1, y2, y3);
                q3 += dots(w3, y0, y1, y2, y3);
#endif
            }
            a.s0 += vec4<f32>(p0);
            a.s1 += vec4<f32>(p1);
            a.s2 += vec4<f32>(p2);
            a.s3 += vec4<f32>(p3);
#ifdef TN64
            b.s0 += vec4<f32>(q0);
            b.s1 += vec4<f32>(q1);
            b.s2 += vec4<f32>(q2);
            b.s3 += vec4<f32>(q3);
#endif
        }
#else
        for (var k4 = 0u; k4 < KC / 4u; k4++) {
            let x0 = xs[cg * RS + k4];
            let x1 = xs[(cg + 8u) * RS + k4];
            let x2 = xs[(cg + 16u) * RS + k4];
            let x3 = xs[(cg + 24u) * RS + k4];
            a.s0 += dots(ws[rg * RS + k4], x0, x1, x2, x3);
            a.s1 += dots(ws[(rg + 16u) * RS + k4], x0, x1, x2, x3);
            a.s2 += dots(ws[(rg + 32u) * RS + k4], x0, x1, x2, x3);
            a.s3 += dots(ws[(rg + 48u) * RS + k4], x0, x1, x2, x3);
        }
#endif
        workgroupBarrier();
    }
    let r = row0 + rg;
    for (var j = 0u; j < 4u; j++) {
        store(col0 + cg + 8u * j, j, r, a.s0, a.s1, a.s2, a.s3);
#ifdef TN64
        store(col0 + 32u + cg + 8u * j, j, r, b.s0, b.s1, b.s2, b.s3);
#endif
    }
}
