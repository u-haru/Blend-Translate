// Embedding lookup from a Q4_K table (ggml block layout: 144-byte blocks of 256 values, rows of
// kb blocks): out[t][0..256*kb) = dequant(row ids[t]).
// One thread per qs word (32 per block): 4 values of sub-block 2j and 4 of sub-block 2j+1, with
// ggml's float order (d * sc) * q - (dmin * m). Bindings are appended by kernels/get_rows_q4k.ts.

struct Params {
    total: u32,  // n * kb * 32
    kb: u32,     // blocks per row
    rows: u32,   // rows in the table (ids are clamped)
    ids_off: u32,
    w_off: u32,  // in words
    o_off: u32,
    o_s: u32,
};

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

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let g = (wid.y * nwg.x + wid.x) * 64u + li;
    if (g >= P.total) {
        return;
    }
    let per = P.kb * 32u;
    let t = g / per;
    let rem = g % per;
    let blk = rem / 32u;
    let i = rem % 32u;
    let id = min(BUF_IDS[P.ids_off + t], P.rows - 1u);
    let bw = P.w_off + (id * P.kb + blk) * 36u;
    let dm = unpack2x16float(BUF_W[bw]);
    let s0 = BUF_W[bw + 1u];
    let s1 = BUF_W[bw + 2u];
    let s2 = BUF_W[bw + 3u];
    let j = i / 8u;
    let a = scale_min(s0, s1, s2, 2u * j);
    let b = scale_min(s0, s1, s2, 2u * j + 1u);
    let dl = dm.x * a.x;
    let ml = dm.y * a.y;
    let dh = dm.x * b.x;
    let mh = dm.y * b.y;
    let q = BUF_W[bw + 4u + i];
    let ob = P.o_off + t * P.o_s + blk * 256u + 64u * j + 4u * (i % 8u);
    for (var e = 0u; e < 4u; e++) {
        BUF_O[ob + e] = bitcast<u32>(dl * f32((q >> (8u * e)) & 15u) - ml);
        BUF_O[ob + 32u + e] = bitcast<u32>(dh * f32((q >> (8u * e + 4u)) & 15u) - mh);
    }
}
