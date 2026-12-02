// Matrix (Q4_K / Q6_K, ggml block layout) × many activation columns (prompt tokens): a tiled
// GEMM for when the matvec (mul_mat_vec_k.wgsl, 1..8 columns per call) would dequantize every
// weight again for each group of 8 columns.
//
// A workgroup computes a tile of TM = 64 output rows × TN = 32 columns. It walks K in chunks of
// KC = 32 values (one Q4_K sub-block / one Q6_K quadrant of a half): the 64 rows' 32 weights are
// dequantized once into workgroup memory (ws, [k][row]), the 32 columns' 32 inputs loaded next to
// them (xs, [k][col]), and each of the 128 threads accumulates a 4 × 4 block of outputs from
// them. Dequantizing is shared by all TN columns, so on GPUs where the matvec is compute-bound
// (Apple's) a prompt costs mostly the multiply-adds.
//
// Defines: Q4_K or Q6_K; F16: the input is f16 (two per u32; offsets and strides in halves),
// else f32. Core WGSL only; 12 KiB of workgroup memory.
// HALF (needs shader-f16): the tiles are kept in f16 (6 KiB) and multiplied in f16, 8 products
// at a time before they are added to the f32 sums (GPUs with fast f16 math: Apple's).

#ifdef HALF
enable f16;
alias S = f16;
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
@group(0) @binding(1) var<storage, read_write> src1: array<u32>;
#else
@group(0) @binding(1) var<storage, read_write> src1: array<vec4<f32>>;
#endif
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const TM: u32 = 64u;
const TN: u32 = 32u;
const KC: u32 = 32u;

var<workgroup> ws: array<vec4<S>, 512>; // [KC][TM / 4]
var<workgroup> xs: array<vec4<S>, 256>; // [KC][TN / 4]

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

// 8 input values of column c at k (k multiple of 8), zeros past n.
fn load_x(c: u32, k: u32) -> array<vec4<f32>, 2> {
    var out: array<vec4<f32>, 2>;
    if (c >= params.n) {
        return out;
    }
    let at = params.offset_src1 + c * params.stride_src1 + k;
#ifdef F16
    let w = at / 2u;
    out[0] = vec4<f32>(unpack2x16float(src1[w]), unpack2x16float(src1[w + 1u]));
    out[1] = vec4<f32>(unpack2x16float(src1[w + 2u]), unpack2x16float(src1[w + 3u]));
#else
    out[0] = src1[at / 4u];
    out[1] = src1[at / 4u + 1u];
#endif
    return out;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let row0 = wid.x * TM;
    let col0 = wid.y * TN;
    let rg = li % 16u; // rows 4rg .. 4rg + 3 of the tile
    let cg = li / 16u; // columns 4cg .. 4cg + 3
    // loaders: weights of row li / 2, values 16 (li % 2) ..; input of column li / 4, values 8 (li % 4) ..
    let lr = li >> 1u;
    let lh = li & 1u;
    let wrow = min(row0 + lr, params.m - 1u);
    let lc = li >> 2u;
    let lk = li & 3u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let chunks = params.k / KC;
    for (var kc = 0u; kc < chunks; kc++) {
        let wv = dequant(wrow, kc, lh);
        for (var i = 0u; i < 4u; i++) {
            for (var e = 0u; e < 4u; e++) {
                let k = 16u * lh + 4u * i + e;
                ws[k * (TM / 4u) + lr / 4u][lr % 4u] = S(wv[i][e]);
            }
        }
        let xv = load_x(col0 + lc, kc * KC + 8u * lk);
        for (var i = 0u; i < 2u; i++) {
            for (var e = 0u; e < 4u; e++) {
                let k = 8u * lk + 4u * i + e;
                xs[k * (TN / 4u) + lc / 4u][lc % 4u] = S(xv[i][e]);
            }
        }
        workgroupBarrier();
#ifdef HALF
        for (var k0 = 0u; k0 < KC; k0 += 8u) {
            var p0 = vec4<f16>(0.0h);
            var p1 = vec4<f16>(0.0h);
            var p2 = vec4<f16>(0.0h);
            var p3 = vec4<f16>(0.0h);
            for (var k = k0; k < k0 + 8u; k++) {
                let a = ws[k * (TM / 4u) + rg];
                let b = xs[k * (TN / 4u) + cg];
                p0 = fma(vec4<f16>(a.x), b, p0);
                p1 = fma(vec4<f16>(a.y), b, p1);
                p2 = fma(vec4<f16>(a.z), b, p2);
                p3 = fma(vec4<f16>(a.w), b, p3);
            }
            acc0 += vec4<f32>(p0);
            acc1 += vec4<f32>(p1);
            acc2 += vec4<f32>(p2);
            acc3 += vec4<f32>(p3);
        }
#else
        for (var k = 0u; k < KC; k++) {
            let a = ws[k * (TM / 4u) + rg];
            let b = xs[k * (TN / 4u) + cg];
            acc0 += a.x * b;
            acc1 += a.y * b;
            acc2 += a.z * b;
            acc3 += a.w * b;
        }
#endif
        workgroupBarrier();
    }
    let r = row0 + 4u * rg;
    for (var j = 0u; j < 4u; j++) {
        let c = col0 + 4u * cg + j;
        if (c < params.n) {
            let o = params.offset_dst + c * params.dst_stride + r;
            if (r < params.m) {
                dst[o] = acc0[j];
            }
            if (r + 1u < params.m) {
                dst[o + 1u] = acc1[j];
            }
            if (r + 2u < params.m) {
                dst[o + 2u] = acc2[j];
            }
            if (r + 3u < params.m) {
                dst[o + 3u] = acc3[j];
            }
        }
    }
}
