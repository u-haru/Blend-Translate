// Causal MQA attention over the packed-f16 KV cache: 16 query heads x 128 dims, one shared k/v head.
//
// Token t has (slot, pos) = tok[meta_off + 2t], tok[meta_off + 2t + 1] and q at
// qkv[t * qkv_stride + q_off + head * 128 + d]. It sees the keys at positions lo..pos with
// lo = pos + 1 - window when window != 0 and pos >= window, else 0 (window = 0: full layer).
// Key position k lives in row slot * rows + k % ring of the K/V caches ([row][64] u32, two f16 per
// u32). Iterating key *positions* (not rows) is what makes the wrapped ring correct: the window
// range has at most `window` <= ring positions, so they map to distinct rows, and each row holds
// that position provided nothing newer than pos overwrote it. In decode that always holds with
// ring = 2048. In prefill, kv_write stores the whole chunk p0..p1 before attention runs, so the
// row of position k is clobbered by k + ring if k + ring <= p1; the first query p0 needs
// k >= p0 - 2047, hence ring >= 2047 + (p1 - p0 + 1) = 2047 + chunk (e.g. ring 2560 for chunks of
// up to 513 tokens). With ring = 2048 a chunk that reaches past position 2048 would read clobbered
// rows for its earlier queries.
//
// Work split ("flash decoding"): workgroup (t, s) of n * splits takes token t and the s-th of
// `splits` contiguous runs of 64-key tiles of its range. All 16 heads share each K/V row, so one
// workgroup of 256 threads does all heads of its token and reads each row from DRAM once. Per tile:
//   scores   thread (key j = tid % 64, heads 4g..4g+3 with g = tid / 64): loads the whole f16 key
//            row (16 x vec4<u32>, one batch of loads) and dots it with q (f32, pre-scaled, in
//            workgroup memory; all threads of a warp read the same q values -> broadcast)
//   softmax  thread (head h = tid / 16, lane): tile max from 16 partial maxima, online-softmax
//            update of the running max, p = exp(s - m) written back in place, its lane's share of
//            the running sum, and the rescale factor exp(m_old - m_new) for p.v
//   p.v      thread (dim pair 2d, 2d+1 with d = tid % 64, keys 16q..16q+15 of the tile with
//            q = tid / 64): 16 coalesced V loads in one batch, then all 16 heads (32 accumulators)
// One tile costs two round trips to memory; with a single workgroup per SM that latency, not
// bandwidth, is the limit, hence the splits. After the last tile the four key quarters' p.v
// accumulators are summed through workgroup memory (reusing q_sh).
// With splits == 1 the workgroup normalizes and writes dst directly; otherwise it writes its
// unnormalized partial (acc[128], m, l per head) and attention_combine.wgsl merges the splits.
// All softmax arithmetic is f32.
//
// Variants: HALF (shader-f16) keeps q as f16 and computes the q.k dots in f16 (summed in f32);
// SUBGROUPS takes each head's tile max with subgroup shuffles (its 16 lanes are consecutive
// invocations; needs subgroups of >= 16); OUT_F16 writes dst as f16 (pairs packed in u32, offsets
// and strides in halves).

#ifdef HALF
enable f16;
#endif
#ifdef SUBGROUPS
enable subgroups;
#endif

struct Params {
    n: u32,
    splits: u32,
    window: u32,     // 0 = full attention
    ring: u32,       // row of position k = k % ring
    rows: u32,       // rows per slot in the caches
    qkv_stride: u32, // floats per token row of qkv (multiple of 4)
    q_off: u32,      // float offset of q in a row (multiple of 4)
    out_stride: u32, // floats per token row of dst
    out_off: u32,    // float offset in a dst row
    meta_off: u32,   // in u32
    scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> kc: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
#ifdef OUT_F16
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;
#else
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
#endif
// [t][split][head][64] accumulator pairs (dims 2i, 2i+1), and [t][split][head] (max, sum)
@group(0) @binding(5) var<storage, read_write> part: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> part_ml: array<vec2<f32>>;
@group(0) @binding(7) var<uniform> P: Params;

const TILE: u32 = 64u;
const NEG: f32 = -3.0e38; // "minus infinity"; masked scores are exactly NEG

// 16 KiB in all (the core limit), so the small things share these arrays:
#ifdef HALF
// [head][16] x 8 f16 (dims 8c..8c+7, pairs packed as in a K row), times scale; then p.v partials
// (f32 bits)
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
var<workgroup> q_sh: array<vec4<u32>, 512>;
fn qget(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(q_sh[i]);
}
fn qset(i: u32, v: vec4<f32>) {
    q_sh[i] = bitcast<vec4<u32>>(v);
}
#else
var<workgroup> q_sh: array<vec4<f32>, 512>; // [head][32] vec4, times scale; at the end p.v partials
fn qget(i: u32) -> vec4<f32> {
    return q_sh[i];
}
fn qset(i: u32, v: vec4<f32>) {
    q_sh[i] = v;
}
#endif
var<workgroup> s_sh: array<f32, 1024>;      // [head][64] probabilities; also partial max / sums
// 16 K rows of a 16-key step, vec4 c of row r at r * 16 + (c ^ r) (swizzled: the 16 rows read at
// one c hit different banks). Also the tile range at the start, per-head exp(m_old - m_new) as
// bits in kt[h].x during p.v, and the final (max, sum) per head in kt[h].xy.
var<workgroup> kt: array<vec4<u32>, 256>;

// q_h . key row j of kt
fn qk(h: u32, j: u32) -> f32 {
    var acc = 0.0;
    for (var c = 0u; c < 16u; c++) {
        let w = kt[j * 16u + (c ^ j)];
#ifdef HALF
        let q = q_sh[h * 16u + c];
        acc += f32(dot(h4u(q.xy), h4u(w.xy))) + f32(dot(h4u(q.zw), h4u(w.zw)));
#else
        let o = h * 32u + 2u * c;
        acc += dot(q_sh[o], vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y))) +
               dot(q_sh[o + 1u], vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)));
#endif
    }
    return acc;
}

// dims 2d, 2d+1 of the value at position k
fn vload(base: u32, k: u32, d: u32) -> vec2<f32> {
    return unpack2x16float(vc[(base + k % P.ring) * 64u + d]);
}

// 16 keys' value pairs as four 2x4 matrices (columns = keys)
struct V16 { m0: mat4x2<f32>, m1: mat4x2<f32>, m2: mat4x2<f32>, m3: mat4x2<f32> };

fn p4(i: u32) -> vec4<f32> {
    return vec4<f32>(s_sh[i], s_sh[i + 1u], s_sh[i + 2u], s_sh[i + 3u]);
}

// head h's accumulator, rescaled, plus sum over the 16 keys (at s_sh[h * 64 + kb ..]) of p * v
fn pv(acc: vec2<f32>, v: V16, h: u32, kb: u32) -> vec2<f32> {
    let i = h * 64u + kb;
    return acc * bitcast<f32>(kt[h].x) + v.m0 * p4(i) + v.m1 * p4(i + 4u) + v.m2 * p4(i + 8u) + v.m3 * p4(i + 12u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
    let wid = wg.x + wg.y * nwg.x;
    if (wid >= P.n * P.splits) {
        return;
    }
    let t = wid / P.splits;
    let sp = wid % P.splits;

    let slot = tok[P.meta_off + 2u * t];
    let pos = tok[P.meta_off + 2u * t + 1u];
    let base = slot * P.rows;
    var lo = 0u;
    if (P.window != 0u && pos >= P.window) {
        lo = pos + 1u - P.window;
    }
    if (tid == 0u) {
        let tiles = (pos - lo + TILE) / TILE; // ceil((pos - lo + 1) / 64)
        let per = (tiles + P.splits - 1u) / P.splits;
        let t0 = min(sp * per, tiles);
        kt[0] = vec4<u32>(t0, min(t0 + per, tiles), 0u, 0u);
    }
    let qb = (t * P.qkv_stride + P.q_off) / 4u;
#ifdef HALF
    {
        let a = clamp(qkv[qb + 2u * tid] * P.scale, vec4<f32>(-65504.0), vec4<f32>(65504.0));
        let b = clamp(qkv[qb + 2u * tid + 1u] * P.scale, vec4<f32>(-65504.0), vec4<f32>(65504.0));
        q_sh[tid] = vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
    }
#else
    for (var i = tid; i < 512u; i += 256u) {
        q_sh[i] = qkv[qb + i] * P.scale;
    }
#endif
    // the tile range must be uniform: the loop below has barriers
    let tr = workgroupUniformLoad(&kt[0]).xy;
    workgroupBarrier(); // before kt is overwritten

    let h = tid >> 4u;    // scores/softmax: head h, keys lane + 16i; K staging: row h, vec4 lane
    let lane = tid & 15u;
    let j = tid & 63u;    // p.v: dim pair
    let g = tid >> 6u;    // p.v: keys 16g..16g+15

    var m_soft = NEG; // running max of head h
    var l_lane = 0.0; // this lane's share of head h's running sum
    var a0 = vec2<f32>(0.0);
    var a1 = vec2<f32>(0.0);
    var a2 = vec2<f32>(0.0);
    var a3 = vec2<f32>(0.0);
    var a4 = vec2<f32>(0.0);
    var a5 = vec2<f32>(0.0);
    var a6 = vec2<f32>(0.0);
    var a7 = vec2<f32>(0.0);
    var a8 = vec2<f32>(0.0);
    var a9 = vec2<f32>(0.0);
    var a10 = vec2<f32>(0.0);
    var a11 = vec2<f32>(0.0);
    var a12 = vec2<f32>(0.0);
    var a13 = vec2<f32>(0.0);
    var a14 = vec2<f32>(0.0);
    var a15 = vec2<f32>(0.0);

    for (var tile = tr.x; tile < tr.y; tile++) {
        let k0 = lo + tile * TILE;
        let cnt = min(TILE, pos + 1u - k0);
        let last = k0 + cnt - 1u;

        // K tile: all 64 rows in one batch of coalesced loads (thread: vec4 `lane` of rows
        // h + 16i; past cnt re-read the last valid row), staged through kt 16 rows at a time
        let x0 = kc[(base + min(k0 + h, last) % P.ring) * 16u + lane];
        let x1 = kc[(base + min(k0 + h + 16u, last) % P.ring) * 16u + lane];
        let x2 = kc[(base + min(k0 + h + 32u, last) % P.ring) * 16u + lane];
        let x3 = kc[(base + min(k0 + h + 48u, last) % P.ring) * 16u + lane];
        // p.v: dims 2j, 2j+1 over keys 16g..16g+15 (past cnt: p = 0, re-read the last valid
        // row); issued together with the K loads so a tile waits on memory once
        let kq = 16u * g;
        let v0 = vload(base, min(k0 + kq, last), j);
        let v1 = vload(base, min(k0 + kq + 1u, last), j);
        let v2 = vload(base, min(k0 + kq + 2u, last), j);
        let v3 = vload(base, min(k0 + kq + 3u, last), j);
        let v4 = vload(base, min(k0 + kq + 4u, last), j);
        let v5 = vload(base, min(k0 + kq + 5u, last), j);
        let v6 = vload(base, min(k0 + kq + 6u, last), j);
        let v7 = vload(base, min(k0 + kq + 7u, last), j);
        let v8 = vload(base, min(k0 + kq + 8u, last), j);
        let v9 = vload(base, min(k0 + kq + 9u, last), j);
        let v10 = vload(base, min(k0 + kq + 10u, last), j);
        let v11 = vload(base, min(k0 + kq + 11u, last), j);
        let v12 = vload(base, min(k0 + kq + 12u, last), j);
        let v13 = vload(base, min(k0 + kq + 13u, last), j);
        let v14 = vload(base, min(k0 + kq + 14u, last), j);
        let v15 = vload(base, min(k0 + kq + 15u, last), j);
        let v = V16(mat4x2<f32>(v0, v1, v2, v3), mat4x2<f32>(v4, v5, v6, v7),
                    mat4x2<f32>(v8, v9, v10, v11), mat4x2<f32>(v12, v13, v14, v15));
        let ks = h * 16u + (lane ^ h);
        var sc = vec4<f32>(NEG);
        kt[ks] = x0;
        workgroupBarrier();
        if (lane < cnt) {
            sc.x = qk(h, lane);
        }
        workgroupBarrier();
        kt[ks] = x1;
        workgroupBarrier();
        if (lane + 16u < cnt) {
            sc.y = qk(h, lane);
        }
        workgroupBarrier();
        kt[ks] = x2;
        workgroupBarrier();
        if (lane + 32u < cnt) {
            sc.z = qk(h, lane);
        }
        workgroupBarrier();
        kt[ks] = x3;
        workgroupBarrier();
        if (lane + 48u < cnt) {
            sc.w = qk(h, lane);
        }

        // softmax of head h: tile max, new running max, probabilities, rescale factor
#ifdef SUBGROUPS
        var mx = max(max(sc.x, sc.y), max(sc.z, sc.w));
        mx = max(mx, subgroupShuffleXor(mx, 8u));
        mx = max(mx, subgroupShuffleXor(mx, 4u));
        mx = max(mx, subgroupShuffleXor(mx, 2u));
        mx = max(mx, subgroupShuffleXor(mx, 1u));
#else
        s_sh[tid] = max(max(sc.x, sc.y), max(sc.z, sc.w));
        workgroupBarrier();
        var mx = NEG;
        for (var i = 0u; i < 16u; i++) {
            mx = max(mx, s_sh[h * 16u + i]);
        }
        workgroupBarrier();
#endif
        let m_new = max(m_soft, mx);
        let alpha = select(exp(m_soft - m_new), 0.0, m_soft <= NEG);
        m_soft = m_new;
        let p = select(vec4<f32>(0.0), exp(sc - m_new), sc > vec4<f32>(NEG));
        let hb = h * 64u + lane;
        s_sh[hb] = p.x;
        s_sh[hb + 16u] = p.y;
        s_sh[hb + 32u] = p.z;
        s_sh[hb + 48u] = p.w;
        l_lane = l_lane * alpha + (p.x + p.y) + (p.z + p.w);
        if (lane == 0u) {
            kt[h].x = bitcast<u32>(alpha);
        }
        workgroupBarrier();

        // p.v: dims 2j, 2j+1 over keys 16g..16g+15, values loaded at the top of the tile
        a0 = pv(a0, v, 0u, kq);
        a1 = pv(a1, v, 1u, kq);
        a2 = pv(a2, v, 2u, kq);
        a3 = pv(a3, v, 3u, kq);
        a4 = pv(a4, v, 4u, kq);
        a5 = pv(a5, v, 5u, kq);
        a6 = pv(a6, v, 6u, kq);
        a7 = pv(a7, v, 7u, kq);
        a8 = pv(a8, v, 8u, kq);
        a9 = pv(a9, v, 9u, kq);
        a10 = pv(a10, v, 10u, kq);
        a11 = pv(a11, v, 11u, kq);
        a12 = pv(a12, v, 12u, kq);
        a13 = pv(a13, v, 13u, kq);
        a14 = pv(a14, v, 14u, kq);
        a15 = pv(a15, v, 15u, kq);
        workgroupBarrier();
    }

    // Sum the four key quarters' accumulators (q_sh as [8 head pairs][64] vec4, quarter 3 -> 2 ->
    // 1 -> 0), and the 16 lanes' sums per head.
    s_sh[tid] = l_lane;
    workgroupBarrier(); // q_sh no longer read by scores (the loop may have run zero times)
    let o = j;
    for (var qd = 3u; qd > 0u; qd--) {
        if (g == qd) {
            if (qd < 3u) {
                a0 += qget(o).xy;
                a1 += qget(o).zw;
                a2 += qget(o + 64u).xy;
                a3 += qget(o + 64u).zw;
                a4 += qget(o + 128u).xy;
                a5 += qget(o + 128u).zw;
                a6 += qget(o + 192u).xy;
                a7 += qget(o + 192u).zw;
                a8 += qget(o + 256u).xy;
                a9 += qget(o + 256u).zw;
                a10 += qget(o + 320u).xy;
                a11 += qget(o + 320u).zw;
                a12 += qget(o + 384u).xy;
                a13 += qget(o + 384u).zw;
                a14 += qget(o + 448u).xy;
                a15 += qget(o + 448u).zw;
            }
            qset(o, vec4<f32>(a0, a1));
            qset(o + 64u, vec4<f32>(a2, a3));
            qset(o + 128u, vec4<f32>(a4, a5));
            qset(o + 192u, vec4<f32>(a6, a7));
            qset(o + 256u, vec4<f32>(a8, a9));
            qset(o + 320u, vec4<f32>(a10, a11));
            qset(o + 384u, vec4<f32>(a12, a13));
            qset(o + 448u, vec4<f32>(a14, a15));
        }
        if (qd == 3u && lane == 0u) {
            var l = 0.0;
            for (var i = 0u; i < 16u; i++) {
                l += s_sh[h * 16u + i];
            }
            kt[h] = vec4<u32>(bitcast<u32>(m_soft), bitcast<u32>(l), 0u, 0u);
        }
        workgroupBarrier();
    }
    if (g != 0u) {
        return;
    }
    let s0 = qget(o);
    let s1 = qget(o + 64u);
    let s2 = qget(o + 128u);
    let s3 = qget(o + 192u);
    let s4 = qget(o + 256u);
    let s5 = qget(o + 320u);
    let s6 = qget(o + 384u);
    let s7 = qget(o + 448u);
    a0 += s0.xy;
    a1 += s0.zw;
    a2 += s1.xy;
    a3 += s1.zw;
    a4 += s2.xy;
    a5 += s2.zw;
    a6 += s3.xy;
    a7 += s3.zw;
    a8 += s4.xy;
    a9 += s4.zw;
    a10 += s5.xy;
    a11 += s5.zw;
    a12 += s6.xy;
    a13 += s6.zw;
    a14 += s7.xy;
    a15 += s7.zw;

    if (P.splits == 1u) {
        let ob = t * P.out_stride + P.out_off + 2u * j;
        store_out(ob, a0, 0u);
        store_out(ob + 128u, a1, 1u);
        store_out(ob + 256u, a2, 2u);
        store_out(ob + 384u, a3, 3u);
        store_out(ob + 512u, a4, 4u);
        store_out(ob + 640u, a5, 5u);
        store_out(ob + 768u, a6, 6u);
        store_out(ob + 896u, a7, 7u);
        store_out(ob + 1024u, a8, 8u);
        store_out(ob + 1152u, a9, 9u);
        store_out(ob + 1280u, a10, 10u);
        store_out(ob + 1408u, a11, 11u);
        store_out(ob + 1536u, a12, 12u);
        store_out(ob + 1664u, a13, 13u);
        store_out(ob + 1792u, a14, 14u);
        store_out(ob + 1920u, a15, 15u);
    } else {
        let hb = (t * P.splits + sp) * 16u;
        let pb = hb * 64u + j;
        part[pb] = a0;
        part[pb + 64u] = a1;
        part[pb + 128u] = a2;
        part[pb + 192u] = a3;
        part[pb + 256u] = a4;
        part[pb + 320u] = a5;
        part[pb + 384u] = a6;
        part[pb + 448u] = a7;
        part[pb + 512u] = a8;
        part[pb + 576u] = a9;
        part[pb + 640u] = a10;
        part[pb + 704u] = a11;
        part[pb + 768u] = a12;
        part[pb + 832u] = a13;
        part[pb + 896u] = a14;
        part[pb + 960u] = a15;
        if (j < 16u) {
            part_ml[hb + j] = bitcast<vec2<f32>>(kt[j].xy);
        }
    }
}

fn store_out(i: u32, a: vec2<f32>, h: u32) {
    let inv = 1.0 / bitcast<f32>(kt[h].y);
#ifdef OUT_F16
    dst[i / 2u] = pack2x16float(clamp(a * inv, vec2<f32>(-65504.0), vec2<f32>(65504.0)));
#else
    dst[i] = a.x * inv;
    dst[i + 1u] = a.y * inv;
#endif
}
