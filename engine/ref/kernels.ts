// The two heavy loops of the CPU reference (matrix x activations, attention), shared by the main
// thread (threads = 0) and the worker pool (engine/ref/worker.ts). Work is split into items that
// callers grab with `next()` (an atomic counter in the worker pool), so any number of threads can
// run the same job. Storage is f32; every dot product accumulates in f64.

import { dequantRow } from '../quant-ref';

export type WType = 'Q4_K' | 'Q6_K' | 'F32';

// y[t][r] = sum_i W[r][i] * x[t][i] for rows r of W (ggml [K, N]: N rows of K values), tokens t < n.
export type MatJob = {
  op: 'mat';
  type: WType;
  w: Uint8Array; // the tensor's bytes (ggml block layout, rows of K values)
  K: number;
  N: number;
  x: Float32Array; // [n][K]
  y: Float32Array; // [n][N]
  n: number;
  q8?: boolean; // round x like llama.cpp's CPU matmul does (q8_K blocks of 256), see quantizeQ8K
};

// Causal attention for n query tokens at positions pos0..pos0+n-1 over the cached keys/values of
// positions 0..pos0+n-1 (cache rows are positions). Keys at position j are visible to the query at
// position p iff j <= p and p - j < window.
export type AttnJob = {
  op: 'attn';
  q: Float32Array; // [n][heads*128] (after norm + rope)
  k: Float32Array; // cache [pos][128] (after norm + rope)
  v: Float32Array; // cache [pos][128]
  o: Float32Array; // [n][heads*128]
  n: number;
  pos0: number;
  heads: number;
  window: number; // Infinity for full attention
  scale: number;
};

export type Job = MatJob | AttnJob;

export const TILE = 8; // rows of W dequantized together, then multiplied with every token

const f64 = new Map<number, Float64Array>();
function scratch(id: number, len: number) {
  let a = f64.get(id);
  if (!a || a.length < len) f64.set(id, (a = new Float64Array(len)));
  return a;
}

// Number of work items of a job (what `next()` hands out).
export function items(job: Job) {
  return job.op === 'mat' ? Math.ceil(job.N / TILE) : job.n * job.heads;
}

export function run(job: Job, next: () => number) {
  if (job.op === 'mat') runMat(job, next);
  else runAttn(job, next);
}

function runMat(j: MatJob, next: () => number) {
  const { K, N, n } = j;
  const x = scratch(0, n * K);
  for (let i = 0; i < n * K; i++) x[i] = j.x[i];
  if (j.q8) quantizeQ8K(x.subarray(0, n * K));
  const w = scratch(1, TILE * K);
  const nItems = Math.ceil(N / TILE);
  for (let it = next(); it < nItems; it = next()) {
    const r0 = it * TILE, r1 = Math.min(N, r0 + TILE);
    for (let r = r0; r < r1; r++) {
      const row = w.subarray((r - r0) * K, (r - r0 + 1) * K);
      if (j.type === 'F32') {
        const f = new Float32Array(j.w.buffer, j.w.byteOffset + r * K * 4, K);
        for (let i = 0; i < K; i++) row[i] = f[i];
      } else dequantRow(j.type, j.w, r, K, row);
    }
    for (let t = 0; t < n; t++) {
      const xo = t * K;
      for (let r = r0; r < r1; r++) {
        const wo = (r - r0) * K;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let i = 0; i < K; i += 4) {
          a0 += w[wo + i] * x[xo + i];
          a1 += w[wo + i + 1] * x[xo + i + 1];
          a2 += w[wo + i + 2] * x[xo + i + 2];
          a3 += w[wo + i + 3] * x[xo + i + 3];
        }
        j.y[t * N + r] = a0 + a1 + a2 + a3;
      }
    }
  }
}

// In place: x -> its q8_K round trip (ggml quantize_row_q8_K_ref: per 256 values, the value of
// largest magnitude maps to -127, q = min(127, round(-127/max * x)), x' = q * max/-127). Only for
// tests that compare against llama.cpp's CPU backend; not part of the model.
export function quantizeQ8K(x: Float64Array) {
  for (let b = 0; b < x.length; b += 256) {
    let max = 0, amax = 0;
    for (let i = b; i < b + 256; i++) {
      const ax = Math.abs(x[i]);
      if (ax > amax) (amax = ax), (max = x[i]);
    }
    if (!amax) {
      x.fill(0, b, b + 256);
      continue;
    }
    const iscale = Math.fround(-127 / max), d = Math.fround(1 / iscale);
    for (let i = b; i < b + 256; i++) x[i] = Math.min(127, Math.round(Math.fround(iscale * x[i]))) * d;
  }
}

function runAttn(j: AttnJob, next: () => number) {
  const D = 128, qw = j.heads * D;
  const s = scratch(2, j.pos0 + j.n);
  const acc = scratch(3, D);
  for (let it = next(); it < j.n * j.heads; it = next()) {
    const t = Math.floor(it / j.heads), h = it % j.heads, p = j.pos0 + t;
    const lo = Math.max(0, p - j.window + 1);
    const qo = t * qw + h * D;
    let m = -Infinity;
    for (let kp = lo; kp <= p; kp++) {
      let a = 0;
      const ko = kp * D;
      for (let i = 0; i < D; i++) a += j.q[qo + i] * j.k[ko + i];
      s[kp] = a * j.scale;
      if (s[kp] > m) m = s[kp];
    }
    let sum = 0;
    for (let kp = lo; kp <= p; kp++) sum += (s[kp] = Math.exp(s[kp] - m));
    acc.fill(0);
    for (let kp = lo; kp <= p; kp++) {
      const wgt = s[kp] / sum, vo = kp * D;
      for (let i = 0; i < D; i++) acc[i] += wgt * j.v[vo + i];
    }
    for (let i = 0; i < D; i++) j.o[qo + i] = acc[i];
  }
}
