// Multi-column mat-vec for Q4_K / Q6_K weights in ggml's block layout, for decode batches of
// 1..8 columns (tokens). More columns run as groups of params.n columns in one dispatch: group z
// (workgroup_id.z) reads and writes the columns from 8z on.
//
// What limits it is not the weights (read once) but reading the input for every output row and
// column. So each thread handles ROWS output rows (1, 2 or 4) over a strided slice of K and reads
// each piece of input once for all of them, and per-column sums live in named vec4 registers
// (columns 0-3, 4-7): an accumulator array indexed by a loop variable ended up in local memory and
// was ~5x slower. Columns past params.n repeat the last real column and are discarded.
//
// Two input formats:
//   default  src1 = f32 activations; each 4-value run of weights is fully dequantized (scale and
//            min folded in), so a column costs one f32 dot product per run.
//   DP4A     src1 = activations pre-quantized to q8_1 blocks (32 x int8 + f16 scale d + f16 d*sum),
//            as ggml's quantize_q8 writes them; weights stay packed and go through dot4I8Packed.
//            4x less input to read and almost no unpacking. Needs the WGSL language feature
//            packed_4x8_integer_dot_product (not a device feature; Chrome ships it everywhere).
//
// Otherwise core WGSL only — no subgroups, no f16 — 64 threads and up to 8KB of workgroup memory,
// so it runs on any WebGPU device (phones included).
//
// Defines: Q4_K or Q6_K; DP4A; width: none = 1 column, MULTI = 4, MULTI + COLS8 = 8; rows per
// thread: none = 1, ROWS2 = 2, ROWS2 + ROWS4 = 4; LANES (threads sharing one row, divides 64).
// Bindings and params match ggml-webgpu's mul_mat, so the same shader runs inside ggml.

//   F16      src1 = activations as f16 (two per u32; from pack_f16.wgsl, or written as f16 by the
//            kernel that produced them; offset_src1 / stride_11 in halves): half the input reads,
//            core WGSL only (unpack2x16float). With HALF (needs shader-f16) the weights are also
//            dequantized and multiplied in f16; the sums stay f32.
//   SUBGROUPS  the LANES partial sums of a row are added with subgroup shuffles instead of
//            workgroup memory and a barrier (needs the subgroups feature and a subgroup size >=
//            LANES; a row's lanes are consecutive invocations, so they share a subgroup).

#ifdef DP4A
requires packed_4x8_integer_dot_product;
#endif
#ifdef HALF
enable f16;
#endif
#ifdef SUBGROUPS
enable subgroups;
#endif

struct MulMatParams {
    offset_src0: u32, // in blocks
    offset_src1: u32, // in floats (f32 input only)
    offset_dst: u32,  // in floats
    m: u32,           // output rows
    n: u32,           // columns
    k: u32,           // inner dimension (multiple of 256)
    stride_01: u32,   // blocks per weight row
    stride_11: u32,   // floats per input column (f32 input only)
    stride_02: u32,
    stride_12: u32,
    stride_03: u32,
    stride_13: u32,   // engine: floats between dst columns (0 = m, as ggml lays dst out)
    bs02: u32,
    bs03: u32,
    broadcast2: u32,
    broadcast3: u32
};

// read_write although never written: ggml can place src1 and dst in one buffer, and WebGPU does not
// allow a read-only and a writable binding of the same buffer in one dispatch (even disjoint ranges).
@group(0) @binding(0) var<storage, read_write> src0: array<u32>;
#ifdef DP4A
// q8_1 blocks, 9 words each ([d, d*sum] as f16x2, then 32 x i8), column c at c * (k / 32) blocks
@group(0) @binding(1) var<storage, read_write> src1q: array<u32>;
#else
#ifdef F16
// 4 f16 values per element
@group(0) @binding(1) var<storage, read_write> src1h: array<vec2<u32>>;
#else
@group(0) @binding(1) var<storage, read_write> src1: array<vec4<f32>>;
#endif
#endif
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: MulMatParams;

// Type of the dequantized weights and the products (f16 with HALF).
#ifdef HALF
alias F = f16;
#else
alias F = f32;
#endif
alias V4 = vec4<F>;

#ifdef HALF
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
#endif

const WG: u32 = 64u;
#ifdef ROWS4
const ROWS: u32 = 4u;
#else
#ifdef ROWS2
const ROWS: u32 = 2u;
#else
const ROWS: u32 = 1u;
#endif
#endif
const ROWS_PER_WG: u32 = (WG / LANES) * ROWS;

#ifndef SUBGROUPS
var<workgroup> partial: array<f32, WG * 8u * ROWS>;
#endif

// Per-column sums: a = columns 0-3, b = columns 4-7.
struct S8 { a: vec4<f32>, b: vec4<f32> };

fn add8(s: S8, t: S8) -> S8 {
    return S8(s.a + t.a, s.b + t.b);
}

// Where each column's input starts (vec4 units for f32 input, words for q8_1).
struct XB { i0: u32, i1: u32, i2: u32, i3: u32, i4: u32, i5: u32, i6: u32, i7: u32 };

var<private> col0: u32; // first column of this workgroup's group (8 * workgroup_id.z)

fn xbase(c: u32) -> u32 {
    let col = col0 + min(c, params.n - 1u);
#ifdef DP4A
    return params.offset_src1 + col * (params.k / 32u) * 9u; // offset in words
#else
#ifdef F16
    return params.offset_src1 / 4u + col * (params.stride_11 / 4u); // in halves
#else
    return params.offset_src1 / 4u + col * (params.stride_11 / 4u);
#endif
#endif
}

// 4 bytes of w, each shifted right by `shift` and masked, as floats.
fn bytes4(w: u32, shift: u32, mask: u32) -> V4 {
    return V4(F((w >> shift) & mask), F((w >> (8u + shift)) & mask),
              F((w >> (16u + shift)) & mask), F((w >> (24u + shift)) & mask));
}

#ifdef Q4_K
const BLOCK_BYTES: u32 = 144u;

// Byte i (0..11) of the packed scales.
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

// Group j (sub-blocks 2j, 2j+1) of the block at word bw: (scale lo, scale hi, min lo, min hi),
// each already multiplied by d / dmin.
fn coef_q4(bw: u32, j: u32) -> vec4<f32> {
    let dm = unpack2x16float(src0[bw]);
    let s0 = src0[bw + 1u];
    let s1 = src0[bw + 2u];
    let s2 = src0[bw + 3u];
    let a = scale_min(s0, s1, s2, 2u * j);
    let b = scale_min(s0, s1, s2, 2u * j + 1u);
    return vec4<f32>(dm.x * a.x, dm.x * b.x, dm.y * a.y, dm.y * b.y);
}
#endif

#ifdef Q6_K
const BLOCK_BYTES: u32 = 210u;

// 32-bit word at a 2-byte aligned byte offset (Q6_K blocks are 210 bytes).
fn word_at(byte_off: u32) -> u32 {
    let i = byte_off >> 2u;
    if ((byte_off & 3u) == 0u) {
        return src0[i];
    }
    return (src0[i] >> 16u) | (src0[i + 1u] << 16u);
}

fn i8f(w: u32, b: u32) -> f32 {
    return f32(bitcast<i32>(w << (24u - 8u * b)) >> 24u);
}

// Group j = (half h = j/2, 16-value slice lq = 16*(j%2)) of the block at byte blk: d * scale for
// the four runs at +0, +32, +64, +96 values of that half.
fn coef_q6(blk: u32, j: u32) -> vec4<f32> {
    let h = j >> 1u;
    let is = j & 1u;
    let d = unpack2x16float(word_at(blk + 208u)).x;
    let sw0 = word_at(blk + 192u + 8u * h);
    let sw1 = word_at(blk + 196u + 8u * h);
    return vec4<f32>(i8f(sw0, is), i8f(sw0, is + 2u), i8f(sw1, is), i8f(sw1, is + 2u)) * d;
}
#endif

#ifndef DP4A
// ---- f32 input -------------------------------------------------------------------------------

// The same 4 values of x for each column.
struct X8 {
    c0: V4, c1: V4, c2: V4, c3: V4,
    c4: V4, c5: V4, c6: V4, c7: V4
};

// 4 values of x at element i (vec4 units for f32 input, vec2<u32> units for f16 input).
fn ldx(i: u32) -> V4 {
#ifdef F16
    let h = src1h[i];
#ifdef HALF
    return h4u(h);
#else
    return vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y));
#endif
#else
    return src1[i];
#endif
}

fn load_x(xb: XB, o: u32) -> X8 {
    var x: X8;
    x.c0 = ldx(xb.i0 + o);
#ifdef MULTI
    x.c1 = ldx(xb.i1 + o);
    x.c2 = ldx(xb.i2 + o);
    x.c3 = ldx(xb.i3 + o);
#endif
#ifdef COLS8
    x.c4 = ldx(xb.i4 + o);
    x.c5 = ldx(xb.i5 + o);
    x.c6 = ldx(xb.i6 + o);
    x.c7 = ldx(xb.i7 + o);
#endif
    return x;
}

// w · x for every column (a dot of 4 in F, summed in f32).
fn dot8(w: V4, x: X8) -> S8 {
    var s: S8;
    s.a.x = f32(dot(w, x.c0));
#ifdef MULTI
    s.a.y = f32(dot(w, x.c1));
    s.a.z = f32(dot(w, x.c2));
    s.a.w = f32(dot(w, x.c3));
#endif
#ifdef COLS8
    s.b = vec4<f32>(f32(dot(w, x.c4)), f32(dot(w, x.c5)), f32(dot(w, x.c6)), f32(dot(w, x.c7)));
#endif
    return s;
}

#ifdef HALF
// Small integers to f16 without conversions: or-ing 0x6400 (1024.0) into a half whose low bits
// hold b < 1024 gives exactly 1024 + b. `lo` has the even bytes' values in bits 0..9 and 16..25,
// `hi` the odd ones'; the result is (b0, b1, b2, b3) - off, exact.
fn h4(lo: u32, hi: u32, off: f16) -> vec4<f16> {
    let a = h2(lo | 0x64006400u);
    let b = h2(hi | 0x64006400u);
    return vec4<f16>(a.x, b.x, a.y, b.y) - vec4<f16>(1024.0h + off);
}
#endif

#ifdef Q4_K
// One weight row's contribution from qs word i of group j: 4 values of each sub-block.
fn row_q4(bw: u32, j: u32, i: u32, c: V4, xl: X8, xh: X8) -> S8 {
    let w = src0[bw + 4u + 8u * j + i];
#ifdef HALF
    let wl = h4(w & 0x000F000Fu, (w >> 8u) & 0x000F000Fu, 0.0h) * c.x - c.z;
    let wh = h4((w >> 4u) & 0x000F000Fu, (w >> 12u) & 0x000F000Fu, 0.0h) * c.y - c.w;
#else
    let wl = bytes4(w, 0u, 15u) * c.x - c.z;
    let wh = bytes4(w, 4u, 15u) * c.y - c.w;
#endif
    return add8(dot8(wl, xl), dot8(wh, xh));
}
#endif

#ifdef Q6_K
// One weight row's contribution from run i of group j; `hi` = false: runs at +0/+32 (x1, x2),
// true: runs at +64/+96 (x1, x2 are then x at +64, +96).
fn row_q6(blk: u32, j: u32, i: u32, c: V4, hi: bool, x1: X8, x2: X8) -> S8 {
    let h = j >> 1u;
    let lq = (j & 1u) * 16u;
    let qa = word_at(blk + 64u * h + lq + 4u * i);
    let qb = word_at(blk + 64u * h + 32u + lq + 4u * i);
    let qh = word_at(blk + 128u + 32u * h + lq + 4u * i);
    let sh = select(0u, 4u, hi);
#ifdef HALF
    // the 6-bit values (4 low bits | 2 high bits << 4), one per byte, then minus 32
    let q1 = ((qa >> sh) & 0x0F0F0F0Fu) | (((qh >> sh) & 0x03030303u) << 4u);
    let q2 = ((qb >> sh) & 0x0F0F0F0Fu) | (((qh >> (sh + 2u)) & 0x03030303u) << 4u);
    let w1 = h4(q1 & 0x00FF00FFu, (q1 >> 8u) & 0x00FF00FFu, 32.0h) * select(c.x, c.z, hi);
    let w2 = h4(q2 & 0x00FF00FFu, (q2 >> 8u) & 0x00FF00FFu, 32.0h) * select(c.y, c.w, hi);
#else
    let w1 = (bytes4(qa, sh, 15u) + 16.0 * bytes4(qh, sh, 3u) - 32.0) * select(c.x, c.z, hi);
    let w2 = (bytes4(qb, sh, 15u) + 16.0 * bytes4(qh, sh + 2u, 3u) - 32.0) * select(c.y, c.w, hi);
#endif
    return add8(dot8(w1, x1), dot8(w2, x2));
}
#endif
#endif // !DP4A

#ifdef DP4A
// ---- q8_1 input ------------------------------------------------------------------------------

// Sum of the 16 int8 products of 4 packed weight words with the 4 input words at xw.
fn dot16(w: vec4<u32>, xw: u32) -> i32 {
    return dot4I8Packed(w.x, src1q[xw]) + dot4I8Packed(w.y, src1q[xw + 1u]) +
           dot4I8Packed(w.z, src1q[xw + 2u]) + dot4I8Packed(w.w, src1q[xw + 3u]);
}

#ifdef Q4_K
const NIB: u32 = 0x0F0F0F0Fu;

// One column: group with qs words (wa, wb) against the q8_1 blocks at word xw (low sub-block) and
// xw + 9 (high sub-block). sum = d_w*sc*d_x*sum(q_w*q_x) - dmin*m*(d_x*sum(q_x)).
fn col_q4(wa: vec4<u32>, wb: vec4<u32>, cf: vec4<f32>, xw: u32) -> f32 {
    let hl = unpack2x16float(src1q[xw]);
    let hh = unpack2x16float(src1q[xw + 9u]);
    let sl = dot16(wa & vec4<u32>(NIB), xw + 1u) + dot16(wb & vec4<u32>(NIB), xw + 5u);
    let sh = dot16((wa >> vec4<u32>(4u)) & vec4<u32>(NIB), xw + 10u) + dot16((wb >> vec4<u32>(4u)) & vec4<u32>(NIB), xw + 14u);
    return cf.x * hl.x * f32(sl) + cf.y * hh.x * f32(sh) - cf.z * hl.y - cf.w * hh.y;
}

fn row_q4(wa: vec4<u32>, wb: vec4<u32>, cf: vec4<f32>, xb: XB, o: u32) -> S8 {
    var s: S8;
    s.a.x = col_q4(wa, wb, cf, xb.i0 + o);
#ifdef MULTI
    s.a.y = col_q4(wa, wb, cf, xb.i1 + o);
    s.a.z = col_q4(wa, wb, cf, xb.i2 + o);
    s.a.w = col_q4(wa, wb, cf, xb.i3 + o);
#endif
#ifdef COLS8
    s.b = vec4<f32>(col_q4(wa, wb, cf, xb.i4 + o), col_q4(wa, wb, cf, xb.i5 + o),
                    col_q4(wa, wb, cf, xb.i6 + o), col_q4(wa, wb, cf, xb.i7 + o));
#endif
    return s;
}
#endif

#ifdef Q6_K
// The four 16-value runs of a group as packed signed int8 (q - 32).
struct W6 { r0: vec4<u32>, r1: vec4<u32>, r2: vec4<u32>, r3: vec4<u32> };

// subtract 32 from every byte (each byte is 0..63), giving 4 packed i8
fn sub32(v: vec4<u32>) -> vec4<u32> {
    return (v + vec4<u32>(0x60606060u)) ^ vec4<u32>(0x80808080u);
}

fn load_w6(blk: u32, j: u32) -> W6 {
    let h = j >> 1u;
    let lq = (j & 1u) * 16u;
    let a0 = blk + 64u * h + lq;
    let qa = vec4<u32>(word_at(a0), word_at(a0 + 4u), word_at(a0 + 8u), word_at(a0 + 12u));
    let qb = vec4<u32>(word_at(a0 + 32u), word_at(a0 + 36u), word_at(a0 + 40u), word_at(a0 + 44u));
    let h0 = blk + 128u + 32u * h + lq;
    let qh = vec4<u32>(word_at(h0), word_at(h0 + 4u), word_at(h0 + 8u), word_at(h0 + 12u));
    let n = vec4<u32>(NIB6);
    let t = vec4<u32>(0x03030303u);
    return W6(sub32((qa & n) | ((qh & t) << vec4<u32>(4u))),
              sub32((qb & n) | (((qh >> vec4<u32>(2u)) & t) << vec4<u32>(4u))),
              sub32(((qa >> vec4<u32>(4u)) & n) | (((qh >> vec4<u32>(4u)) & t) << vec4<u32>(4u))),
              sub32(((qb >> vec4<u32>(4u)) & n) | (((qh >> vec4<u32>(6u)) & t) << vec4<u32>(4u))));
}
const NIB6: u32 = 0x0F0F0F0Fu;

// One column: runs r = 0..3 sit in consecutive q8_1 blocks starting at word xw (block headers);
// the group's 16 values start `lw` words into each block's quants.
fn col_q6(w: W6, cf: vec4<f32>, xw: u32, lw: u32) -> f32 {
    let q = xw + 1u + lw;
    return cf.x * unpack2x16float(src1q[xw]).x * f32(dot16(w.r0, q)) +
           cf.y * unpack2x16float(src1q[xw + 9u]).x * f32(dot16(w.r1, q + 9u)) +
           cf.z * unpack2x16float(src1q[xw + 18u]).x * f32(dot16(w.r2, q + 18u)) +
           cf.w * unpack2x16float(src1q[xw + 27u]).x * f32(dot16(w.r3, q + 27u));
}

fn row_q6(w: W6, cf: vec4<f32>, xb: XB, o: u32, lw: u32) -> S8 {
    var s: S8;
    s.a.x = col_q6(w, cf, xb.i0 + o, lw);
#ifdef MULTI
    s.a.y = col_q6(w, cf, xb.i1 + o, lw);
    s.a.z = col_q6(w, cf, xb.i2 + o, lw);
    s.a.w = col_q6(w, cf, xb.i3 + o, lw);
#endif
#ifdef COLS8
    s.b = vec4<f32>(col_q6(w, cf, xb.i4 + o, lw), col_q6(w, cf, xb.i5 + o, lw),
                    col_q6(w, cf, xb.i6 + o, lw), col_q6(w, cf, xb.i7 + o, lw));
#endif
    return s;
}
#endif
#endif // DP4A

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    col0 = 8u * wid.z;
    let lane = li % LANES;
    let row0 = (wid.y * nwg.x + wid.x) * ROWS_PER_WG;
    let row = row0 + (li / LANES) * ROWS; // this thread: rows row .. row + ROWS - 1
    let zero = S8(vec4<f32>(0.0), vec4<f32>(0.0));
    var acc0 = zero;
    var acc1 = zero;
    var acc2 = zero;
    var acc3 = zero;

    if (row < params.m) {
        let groups = (params.k / 256u) * 4u; // 64-value groups per row
        // rows past m repeat the last row (results discarded)
        let rb0 = (params.offset_src0 + row * params.stride_01) * BLOCK_BYTES;
        let rb1 = (params.offset_src0 + min(row + 1u, params.m - 1u) * params.stride_01) * BLOCK_BYTES;
        let rb2 = (params.offset_src0 + min(row + 2u, params.m - 1u) * params.stride_01) * BLOCK_BYTES;
        let rb3 = (params.offset_src0 + min(row + 3u, params.m - 1u) * params.stride_01) * BLOCK_BYTES;
        let xb = XB(xbase(0u), xbase(1u), xbase(2u), xbase(3u), xbase(4u), xbase(5u), xbase(6u), xbase(7u));

        for (var g = lane; g < groups; g += LANES) {
            let gb = (g >> 2u) * BLOCK_BYTES;
            let j = g & 3u;
#ifdef DP4A
#ifdef Q4_K
            // group j = sub-blocks 2j, 2j+1 = q8_1 blocks 8*block + 2j, +1
            let o = ((g >> 2u) * 8u + 2u * j) * 9u;
            let b0 = (rb0 + gb) >> 2u;
            let q0 = 4u + 8u * j;
            acc0 = add8(acc0, row_q4(vec4<u32>(src0[b0 + q0], src0[b0 + q0 + 1u], src0[b0 + q0 + 2u], src0[b0 + q0 + 3u]),
                                     vec4<u32>(src0[b0 + q0 + 4u], src0[b0 + q0 + 5u], src0[b0 + q0 + 6u], src0[b0 + q0 + 7u]),
                                     coef_q4(b0, j), xb, o));
#ifdef ROWS2
            let b1 = (rb1 + gb) >> 2u;
            acc1 = add8(acc1, row_q4(vec4<u32>(src0[b1 + q0], src0[b1 + q0 + 1u], src0[b1 + q0 + 2u], src0[b1 + q0 + 3u]),
                                     vec4<u32>(src0[b1 + q0 + 4u], src0[b1 + q0 + 5u], src0[b1 + q0 + 6u], src0[b1 + q0 + 7u]),
                                     coef_q4(b1, j), xb, o));
#endif
#ifdef ROWS4
            let b2 = (rb2 + gb) >> 2u;
            let b3 = (rb3 + gb) >> 2u;
            acc2 = add8(acc2, row_q4(vec4<u32>(src0[b2 + q0], src0[b2 + q0 + 1u], src0[b2 + q0 + 2u], src0[b2 + q0 + 3u]),
                                     vec4<u32>(src0[b2 + q0 + 4u], src0[b2 + q0 + 5u], src0[b2 + q0 + 6u], src0[b2 + q0 + 7u]),
                                     coef_q4(b2, j), xb, o));
            acc3 = add8(acc3, row_q4(vec4<u32>(src0[b3 + q0], src0[b3 + q0 + 1u], src0[b3 + q0 + 2u], src0[b3 + q0 + 3u]),
                                     vec4<u32>(src0[b3 + q0 + 4u], src0[b3 + q0 + 5u], src0[b3 + q0 + 6u], src0[b3 + q0 + 7u]),
                                     coef_q4(b3, j), xb, o));
#endif
#endif
#ifdef Q6_K
            // group j = (half h, slice lq): runs in q8_1 blocks 8*block + 4h + 0..3, lq/4 words in
            let o = ((g >> 2u) * 8u + 4u * (j >> 1u)) * 9u;
            let lw = (j & 1u) * 4u;
            let b0 = rb0 + gb;
            acc0 = add8(acc0, row_q6(load_w6(b0, j), coef_q6(b0, j), xb, o, lw));
#ifdef ROWS2
            let b1 = rb1 + gb;
            acc1 = add8(acc1, row_q6(load_w6(b1, j), coef_q6(b1, j), xb, o, lw));
#endif
#ifdef ROWS4
            let b2 = rb2 + gb;
            let b3 = rb3 + gb;
            acc2 = add8(acc2, row_q6(load_w6(b2, j), coef_q6(b2, j), xb, o, lw));
            acc3 = add8(acc3, row_q6(load_w6(b3, j), coef_q6(b3, j), xb, o, lw));
#endif
#endif
#else // f32 input
#ifdef Q4_K
            let b0 = (rb0 + gb) >> 2u;
            let c0 = V4(coef_q4(b0, j));
#ifdef ROWS2
            let b1 = (rb1 + gb) >> 2u;
            let c1 = V4(coef_q4(b1, j));
#endif
#ifdef ROWS4
            let b2 = (rb2 + gb) >> 2u;
            let b3 = (rb3 + gb) >> 2u;
            let c2 = V4(coef_q4(b2, j));
            let c3 = V4(coef_q4(b3, j));
#endif
            for (var i = 0u; i < 8u; i++) {
                let xl = load_x(xb, g * 16u + i);
                let xh = load_x(xb, g * 16u + 8u + i);
                acc0 = add8(acc0, row_q4(b0, j, i, c0, xl, xh));
#ifdef ROWS2
                acc1 = add8(acc1, row_q4(b1, j, i, c1, xl, xh));
#endif
#ifdef ROWS4
                acc2 = add8(acc2, row_q4(b2, j, i, c2, xl, xh));
                acc3 = add8(acc3, row_q4(b3, j, i, c3, xl, xh));
#endif
            }
#endif
#ifdef Q6_K
            let b0 = rb0 + gb;
            let c0 = V4(coef_q6(b0, j));
#ifdef ROWS2
            let b1 = rb1 + gb;
            let c1 = V4(coef_q6(b1, j));
#endif
#ifdef ROWS4
            let b2 = rb2 + gb;
            let b3 = rb3 + gb;
            let c2 = V4(coef_q6(b2, j));
            let c3 = V4(coef_q6(b3, j));
#endif
            let xg = (g >> 2u) * 64u + 32u * (j >> 1u) + (j & 1u) * 4u;
            for (var i = 0u; i < 4u; i++) {
                for (var half = 0u; half < 2u; half++) {
                    let hi = half == 1u;
                    let x1 = load_x(xb, xg + i + 16u * half);
                    let x2 = load_x(xb, xg + i + 16u * half + 8u);
                    acc0 = add8(acc0, row_q6(b0, j, i, c0, hi, x1, x2));
#ifdef ROWS2
                    acc1 = add8(acc1, row_q6(b1, j, i, c1, hi, x1, x2));
#endif
#ifdef ROWS4
                    acc2 = add8(acc2, row_q6(b2, j, i, c2, hi, x1, x2));
                    acc3 = add8(acc3, row_q6(b3, j, i, c3, hi, x1, x2));
#endif
                }
            }
#endif
#endif
        }
    }

    let dst_col_stride = select(params.m, params.stride_13, params.stride_13 != 0u);
    let dst0 = params.offset_dst + col0 * dst_col_stride;
#ifdef SUBGROUPS
    // butterfly over the LANES consecutive invocations of each row: every lane ends with the sums
    for (var s = LANES / 2u; s > 0u; s >>= 1u) {
        acc0 = add8(acc0, S8(subgroupShuffleXor(acc0.a, s), subgroupShuffleXor(acc0.b, s)));
#ifdef ROWS2
        acc1 = add8(acc1, S8(subgroupShuffleXor(acc1.a, s), subgroupShuffleXor(acc1.b, s)));
#endif
#ifdef ROWS4
        acc2 = add8(acc2, S8(subgroupShuffleXor(acc2.a, s), subgroupShuffleXor(acc2.b, s)));
        acc3 = add8(acc3, S8(subgroupShuffleXor(acc3.a, s), subgroupShuffleXor(acc3.b, s)));
#endif
    }
    // lane c (and c + LANES...) writes column c of the thread's rows
    for (var c = lane; c < 8u; c += LANES) {
        if (c < params.n) {
            let o = dst0 + c * dst_col_stride;
            if (row < params.m) {
                dst[o + row] = select(acc0.b[c & 3u], acc0.a[c & 3u], c < 4u);
            }
#ifdef ROWS2
            if (row + 1u < params.m) {
                dst[o + row + 1u] = select(acc1.b[c & 3u], acc1.a[c & 3u], c < 4u);
            }
#endif
#ifdef ROWS4
            if (row + 2u < params.m) {
                dst[o + row + 2u] = select(acc2.b[c & 3u], acc2.a[c & 3u], c < 4u);
            }
            if (row + 3u < params.m) {
                dst[o + row + 3u] = select(acc3.b[c & 3u], acc3.a[c & 3u], c < 4u);
            }
#endif
        }
    }
#else
    // partial[((thread * ROWS) + r) * 8 + column]
    let pb = li * ROWS * 8u;
    partial[pb + 0u] = acc0.a.x; partial[pb + 1u] = acc0.a.y; partial[pb + 2u] = acc0.a.z; partial[pb + 3u] = acc0.a.w;
    partial[pb + 4u] = acc0.b.x; partial[pb + 5u] = acc0.b.y; partial[pb + 6u] = acc0.b.z; partial[pb + 7u] = acc0.b.w;
#ifdef ROWS2
    partial[pb + 8u] = acc1.a.x; partial[pb + 9u] = acc1.a.y; partial[pb + 10u] = acc1.a.z; partial[pb + 11u] = acc1.a.w;
    partial[pb + 12u] = acc1.b.x; partial[pb + 13u] = acc1.b.y; partial[pb + 14u] = acc1.b.z; partial[pb + 15u] = acc1.b.w;
#endif
#ifdef ROWS4
    partial[pb + 16u] = acc2.a.x; partial[pb + 17u] = acc2.a.y; partial[pb + 18u] = acc2.a.z; partial[pb + 19u] = acc2.a.w;
    partial[pb + 20u] = acc2.b.x; partial[pb + 21u] = acc2.b.y; partial[pb + 22u] = acc2.b.z; partial[pb + 23u] = acc2.b.w;
    partial[pb + 24u] = acc3.a.x; partial[pb + 25u] = acc3.a.y; partial[pb + 26u] = acc3.a.z; partial[pb + 27u] = acc3.a.w;
    partial[pb + 28u] = acc3.b.x; partial[pb + 29u] = acc3.b.y; partial[pb + 30u] = acc3.b.z; partial[pb + 31u] = acc3.b.w;
#endif
    workgroupBarrier();

    // sum the LANES partials of each (row, column)
    for (var p = li; p < ROWS_PER_WG * 8u; p += WG) {
        let rr = p / 8u;   // row within the workgroup
        let c = p % 8u;
        let slot = rr / ROWS;
        let r_in = rr % ROWS;
        let r = row0 + rr;
        if (c < params.n && r < params.m) {
            var t = 0.0;
            for (var l = 0u; l < LANES; l++) {
                t += partial[((slot * LANES + l) * ROWS + r_in) * 8u + c];
            }
            dst[dst0 + c * dst_col_stride + r] = t;
        }
    }
#endif
}
