// Browser test for the small kernels (rms_norm, add_rms_norm, rope_neox, swiglu, get_rows_q4k,
// argmax, readback): random inputs (and real norm weights / token_embd), checked against CPU f64,
// plus rough timings for a decode-sized (8 tokens) and a prefill-sized (512 tokens) call.
//
// URL params: mobile=1 (default limits, no features), fallback=1 (software adapter), bench=0,
// rep=20 (dispatches per timing), worker=0 (skip the readback-in-a-worker check).
// The same bundle runs as a module worker (readback check) when loaded without a document.
import { dequantRow } from '../quant-ref';
import { AddRmsNorm } from '../kernels/add_rms_norm';
import { Argmax } from '../kernels/argmax';
import { GetRowsQ4K } from '../kernels/get_rows_q4k';
import { Readback } from '../kernels/readback';
import { RmsNorm } from '../kernels/rms_norm';
import { ROPE_FULL, ROPE_WINDOW, RopeNeox, type RopeParams } from '../kernels/rope_neox';
import { SwiGlu } from '../kernels/swiglu';

const IS_WORKER = typeof document === 'undefined';
const q = new URLSearchParams(location.search);
const MOBILE = q.get('mobile') === '1';
const FALLBACK = q.get('fallback') === '1';
const BENCH = q.get('bench') !== '0';
const REP = +(q.get('rep') ?? 20);
const EPS = 1e-6;
const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = rng(12345);
const randn = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
const randnArr = (n: number, s = 1) => Float32Array.from({ length: n }, () => randn() * s);

async function getDevice() {
  const adapter = await navigator.gpu.requestAdapter(FALLBACK ? { forceFallbackAdapter: true } : {});
  if (!adapter) throw new Error('no WebGPU adapter');
  const ts = !MOBILE && adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice(
    MOBILE
      ? {}
      : {
          requiredFeatures: ts ? ['timestamp-query'] : [],
          requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
        },
  );
  const info = adapter.info;
  return { device, ts, adapter: `${info.vendor} ${info.architecture} ${info.description}`.trim() };
}

function mkbuf(device: GPUDevice, data: ArrayBufferView | number, usage = S) {
  const size = typeof data === 'number' ? data : data.byteLength;
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
  if (typeof data !== 'number') device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, Math.floor(data.byteLength / 4) * 4);
  return b;
}

async function readBuf(device: GPUDevice, b: GPUBuffer) {
  const rb = device.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = device.createCommandEncoder();
  e.copyBufferToBuffer(b, 0, rb, 0, b.size);
  device.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = rb.getMappedRange().slice(0);
  rb.unmap();
  rb.destroy();
  return out;
}

function run(device: GPUDevice, enc: (pass: GPUComputePassEncoder) => void) {
  const e = device.createCommandEncoder();
  const p = e.beginComputePass();
  enc(p);
  p.end();
  device.queue.submit([e.finish()]);
}

// max |got - ref| over the checked elements, relative to the rms of ref
class Err {
  max = 0;
  ss = 0;
  n = 0;
  add(got: number, ref: number) {
    let d: number;
    if (Number.isNaN(got) || Number.isNaN(ref)) d = Number.isNaN(got) && Number.isNaN(ref) ? 0 : Infinity;
    else d = got === ref ? 0 : Math.abs(got - ref);
    if (Number.isNaN(d)) d = Infinity;
    this.max = Math.max(this.max, d);
    if (Number.isFinite(ref)) (this.ss += ref * ref), this.n++;
  }
  get rel() {
    return this.max / Math.max(Math.sqrt(this.ss / Math.max(1, this.n)), 1e-30);
  }
}

// ---- timing ---------------------------------------------------------------------------------------

async function timer(device: GPUDevice, ts: boolean) {
  const qs = ts ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
  const qb = ts ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
  const qr = ts ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : null;
  // µs per encode() call (REP calls in one pass, best of 3)
  return async (enc: (pass: GPUComputePassEncoder) => void, reset: () => void) => {
    const best: number[] = [];
    for (let it = 0; it < 3; it++) {
      reset();
      const e = device.createCommandEncoder();
      const p = e.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
      for (let r = 0; r < REP; r++) enc(p);
      p.end();
      if (qs) e.resolveQuerySet(qs, 0, 2, qb!, 0), e.copyBufferToBuffer(qb!, 0, qr!, 0, 16);
      const t0 = performance.now();
      device.queue.submit([e.finish()]);
      if (qr) {
        await qr.mapAsync(GPUMapMode.READ);
        const [a, b] = new BigInt64Array(qr.getMappedRange());
        best.push(Number(b - a) / 1e3 / REP);
        qr.unmap();
      } else {
        await device.queue.onSubmittedWorkDone();
        best.push(((performance.now() - t0) * 1e3) / REP);
      }
    }
    return +Math.min(...best).toFixed(1);
  };
}

// ---- CPU references -------------------------------------------------------------------------------

function cpuRmsNorm(x: ArrayLike<number>, off: number, dim: number, w: ArrayLike<number>, out: Float64Array, ooff: number) {
  let s = 0;
  for (let i = 0; i < dim; i++) s += x[off + i] * x[off + i];
  const sc = 1 / Math.sqrt(s / dim + EPS);
  for (let i = 0; i < dim; i++) out[ooff + i] = x[off + i] * sc * w[i];
}

// SPEC.md "RoPE", written out directly
function cpuRope(x: Float64Array, off: number, pos: number, p: RopeParams) {
  const nd = 128, nCtx = p.nCtxOrig ?? 4096;
  const corrDim = (r: number) => (nd * Math.log(nCtx / (r * 2 * Math.PI))) / (2 * Math.log(p.base));
  const lo = Math.max(0, Math.floor(corrDim(p.betaFast ?? 32)));
  const hi = Math.min(127, Math.ceil(corrDim(p.betaSlow ?? 1)));
  let mscale = p.attnFactor;
  if (p.extFactor !== 0) mscale *= 1 + 0.1 * Math.log(1 / p.freqScale);
  for (let i = 0; i < 64; i++) {
    const i0 = 2 * i;
    const extrap = pos * Math.pow(p.base, -i0 / nd);
    const interp = p.freqScale * extrap;
    const ramp = 1 - Math.min(1, Math.max(0, (i0 / 2 - lo) / Math.max(0.001, hi - lo)));
    const mix = ramp * p.extFactor;
    const th = p.extFactor !== 0 ? interp * (1 - mix) + extrap * mix : interp;
    const c = Math.cos(th) * mscale, s = Math.sin(th) * mscale;
    const a = x[off + i], b = x[off + i + 64];
    x[off + i] = a * c - b * s;
    x[off + i + 64] = a * s + b * c;
  }
}

// ---- tests ----------------------------------------------------------------------------------------

type Row = { kernel: string; case: string; err: number; ok: boolean; [k: string]: unknown };

async function tensor(name: string) {
  return new Uint8Array(await (await fetch(`/tensor/${encodeURIComponent(name)}`)).arrayBuffer());
}
async function f32tensor(name: string) {
  const u = await tensor(name);
  return new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4);
}

async function testKernels(device: GPUDevice, ts: boolean, log: (r: Row) => void) {
  const time = await timer(device, ts);
  const timings: Record<string, Record<string, number>> = {};
  const T = (k: string, c: string, v: number) => ((timings[k] ??= {})[c] = v);

  const wAttn = await f32tensor('blk.0.attn_norm.weight');
  const wPost = await f32tensor('blk.0.post_attention_norm');
  const wFfn = await f32tensor('blk.0.ffn_norm.weight');
  const wQ = await f32tensor('blk.0.attn_q_norm.weight');
  const wK = await f32tensor('blk.0.attn_k_norm.weight');
  // all norm weights in one buffer at element offsets (as an engine weight arena might hold them)
  const W_ATTN = 64, W_POST = 64 + 1536, W_FFN = 64 + 3072, W_Q = 64 + 4608, W_K = 64 + 4608 + 128;
  const wall = new Float32Array(64 + 4608 + 256);
  wall.set(wAttn, W_ATTN), wall.set(wPost, W_POST), wall.set(wFfn, W_FFN), wall.set(wQ, W_Q), wall.set(wK, W_K);
  const wbuf = mkbuf(device, wall);

  // rms_norm: hidden state, out of place, with offsets and a padded input stride
  {
    const k = new RmsNorm(device);
    for (const n of [8, 512]) {
      const XO = 7, XS = 1536 + 3, OO = 5, OS = 1536;
      const x = randnArr(XO + n * XS, 2);
      const xb = mkbuf(device, x), ob = mkbuf(device, (OO + n * OS) * 4);
      k.reset();
      const enc = (p: GPUComputePassEncoder) =>
        k.encode(p, { x: { buffer: xb, offset: XO, tokenStride: XS }, out: { buffer: ob, offset: OO, tokenStride: OS }, w: { buffer: wbuf, offset: W_ATTN }, n, dim: 1536 });
      run(device, enc);
      const got = new Float32Array(await readBuf(device, ob));
      const ref = new Float64Array(OO + n * OS);
      const e = new Err();
      for (let t = 0; t < n; t++) {
        cpuRmsNorm(x, XO + t * XS, 1536, wAttn, ref, OO + t * OS);
        for (let i = 0; i < 1536; i++) e.add(got[OO + t * OS + i], ref[OO + t * OS + i]);
      }
      log({ kernel: 'rms_norm', case: `hidden n=${n}`, err: e.rel, ok: e.rel < 1e-5 });
      if (BENCH) T('rms_norm (1536)', `n${n}`, await time(enc, () => k.reset()));
      xb.destroy(), ob.destroy();
    }
  }

  // rms_norm: per-head q (16 heads) and k (1 head) in place inside qkv [n][2304]
  {
    const k = new RmsNorm(device);
    for (const n of [8, 512]) {
      const x = randnArr(n * 2304, 3);
      const xb = mkbuf(device, x);
      k.reset();
      const enc = (p: GPUComputePassEncoder) => {
        k.encode(p, { x: { buffer: xb, offset: 0, tokenStride: 2304, headStride: 128 }, heads: 16, w: { buffer: wbuf, offset: W_Q }, n, dim: 128 });
        k.encode(p, { x: { buffer: xb, offset: 2048, tokenStride: 2304 }, w: { buffer: wbuf, offset: W_K }, n, dim: 128 });
      };
      run(device, enc);
      const got = new Float32Array(await readBuf(device, xb));
      const ref = Float64Array.from(x);
      for (let t = 0; t < n; t++) {
        for (let h = 0; h < 16; h++) cpuRmsNorm(x, t * 2304 + h * 128, 128, wQ, ref, t * 2304 + h * 128);
        cpuRmsNorm(x, t * 2304 + 2048, 128, wK, ref, t * 2304 + 2048);
      }
      const e = new Err();
      for (let i = 0; i < n * 2304; i++) e.add(got[i], ref[i]); // v (2176..2303) must be untouched
      log({ kernel: 'rms_norm', case: `q/k heads in place n=${n}`, err: e.rel, ok: e.rel < 1e-5 });
      if (BENCH) T('rms_norm q+k (2 calls)', `n${n}`, await time(enc, () => k.reset()));
      xb.destroy();
    }
  }

  // rms_norm with x and out in one buffer larger than the binding limit (bound as a window)
  if (device.limits.maxStorageBufferBindingSize <= 128 << 20 && device.limits.maxBufferSize >= 144 << 20) {
    const k = new RmsNorm(device);
    const n = 8;
    const big = device.createBuffer({ size: 144 << 20, usage: S });
    const XO = (136 << 18) + 3, OO = 140 << 18; // elements
    const x = randnArr(n * 1536, 2);
    device.queue.writeBuffer(big, XO * 4, x);
    run(device, (p) => k.encode(p, { x: { buffer: big, offset: XO, tokenStride: 1536 }, out: { buffer: big, offset: OO, tokenStride: 1536 }, w: { buffer: wbuf, offset: W_ATTN }, n, dim: 1536 }));
    const rb = device.createBuffer({ size: n * 1536 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e0 = device.createCommandEncoder();
    e0.copyBufferToBuffer(big, OO * 4, rb, 0, n * 1536 * 4);
    device.queue.submit([e0.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy(), big.destroy();
    const ref = new Float64Array(n * 1536);
    const e = new Err();
    for (let t = 0; t < n; t++) cpuRmsNorm(x, t * 1536, 1536, wAttn, ref, t * 1536);
    for (let i = 0; i < n * 1536; i++) e.add(got[i], ref[i]);
    log({ kernel: 'rms_norm', case: 'windowed binding (144 MiB buffer)', err: e.rel, ok: e.rel < 1e-5 });
  }

  // add_rms_norm, with and without the fused next norm
  {
    const k = new AddRmsNorm(device);
    for (const n of [8, 512])
      for (const next of [false, true]) {
        const x = randnArr(n * 1536, 1), y = randnArr(n * 1536, 20);
        const HO = 3;
        const xb = mkbuf(device, x), yb = mkbuf(device, y), hb = mkbuf(device, (HO + n * 1536) * 4);
        k.reset();
        const enc = (p: GPUComputePassEncoder) =>
          k.encode(p, {
            x: { buffer: xb, stride: 1536 },
            y: { buffer: yb, stride: 1536 },
            w: { buffer: wbuf, offset: W_POST },
            n,
            dim: 1536,
            next: next ? { w: { buffer: wbuf, offset: W_FFN }, out: { buffer: hb, offset: HO, stride: 1536 } } : undefined,
          });
        run(device, enc);
        const gx = new Float32Array(await readBuf(device, xb));
        const gh = new Float32Array(await readBuf(device, hb));
        const ex = new Err(), eh = new Err();
        const ny = new Float64Array(1536), rh = new Float64Array(1536);
        for (let t = 0; t < n; t++) {
          cpuRmsNorm(y, t * 1536, 1536, wPost, ny, 0);
          const xn = Array.from({ length: 1536 }, (_, i) => x[t * 1536 + i] + ny[i]);
          for (let i = 0; i < 1536; i++) ex.add(gx[t * 1536 + i], xn[i]);
          if (next) {
            cpuRmsNorm(xn, 0, 1536, wFfn, rh, 0);
            for (let i = 0; i < 1536; i++) eh.add(gh[HO + t * 1536 + i], rh[i]);
          }
        }
        log({ kernel: 'add_rms_norm', case: `n=${n}${next ? ' +next' : ''}`, err: Math.max(ex.rel, eh.rel), errX: ex.rel, errH: eh.rel, ok: ex.rel < 1e-5 && eh.rel < 1e-5 });
        if (BENCH) T(`add_rms_norm${next ? ' +next' : ''}`, `n${n}`, await time(enc, () => k.reset()));
        xb.destroy(), yb.destroy(), hb.destroy();
      }
  }

  // rope_neox: q (16 heads) + k (1 head) of qkv in one call; arbitrary per-token positions
  {
    const k = new RopeNeox(device);
    for (const n of [8, 512])
      for (const [pname, params] of [['full', ROPE_FULL], ['window', ROPE_WINDOW]] as const) {
        const x = randnArr(n * 2304);
        const pos = Uint32Array.from({ length: n }, (_, i) => (i === 0 ? 0 : i === 1 ? 65535 : i === 2 ? 4095 : Math.floor(rand() * (i % 2 ? 4096 : 40000))));
        const PO = 3;
        const posAll = new Uint32Array(PO + n);
        posAll.set(pos, PO);
        const xb = mkbuf(device, x), pb = mkbuf(device, posAll);
        k.reset();
        const enc = (p: GPUComputePassEncoder) =>
          k.encode(p, { x: { buffer: xb, tokenStride: 2304, headStride: 128 }, heads: 17, n, pos: { buffer: pb, offset: PO }, params });
        run(device, enc);
        const got = new Float32Array(await readBuf(device, xb));
        const ref = Float64Array.from(x);
        for (let t = 0; t < n; t++) for (let h = 0; h < 17; h++) cpuRope(ref, t * 2304 + h * 128, pos[t], params);
        const e = new Err();
        for (let i = 0; i < n * 2304; i++) e.add(got[i], ref[i]);
        log({ kernel: 'rope_neox', case: `${pname} n=${n}`, err: e.rel, maxAbs: e.max, ok: e.rel < 1e-5 });
        if (BENCH && pname === 'full') T('rope_neox (17 heads)', `n${n}`, await time(enc, () => k.reset()));
        xb.destroy(), pb.destroy();
      }
  }

  // swiglu
  {
    const k = new SwiGlu(device);
    for (const n of [8, 512]) {
      const u = randnArr(n * 12288, 3);
      u[5] = -100, u[6] = 100, u[7] = -1000, u[6144 + 7] = 2; // exp overflow / saturation
      const ub = mkbuf(device, u), gb = mkbuf(device, n * 6144 * 4);
      k.reset();
      const enc = (p: GPUComputePassEncoder) => k.encode(p, { u: { buffer: ub }, g: { buffer: gb }, n, ff: 6144 });
      run(device, enc);
      const got = new Float32Array(await readBuf(device, gb));
      const e = new Err();
      for (let t = 0; t < n; t++)
        for (let i = 0; i < 6144; i++) {
          const a = u[t * 12288 + i], b = u[t * 12288 + 6144 + i];
          e.add(got[t * 6144 + i], (a / (1 + Math.exp(-a))) * b);
        }
      log({ kernel: 'swiglu', case: `n=${n}`, err: e.rel, ok: e.rel < 1e-5 });
      if (BENCH) T('swiglu (6144)', `n${n}`, await time(enc, () => k.reset()));
      ub.destroy(), gb.destroy();
    }
  }

  // get_rows_q4k on the real token_embd
  {
    const emb = await tensor('token_embd.weight');
    const eb = mkbuf(device, emb, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const k = new GetRowsQ4K(device);
    const row = new Float64Array(1536);
    for (const n of [8, 512]) {
      const ids = Uint32Array.from({ length: n }, (_, i) => (i === 0 ? 0 : i === 1 ? 107519 : i === 2 ? 1 : Math.floor(rand() * 107520)));
      const ib = mkbuf(device, ids), ob = mkbuf(device, n * 1536 * 4);
      k.reset();
      const enc = (p: GPUComputePassEncoder) => k.encode(p, { table: { buffer: eb, rows: 107520, k: 1536 }, ids: { buffer: ib }, out: { buffer: ob }, n });
      run(device, enc);
      const got = new Float32Array(await readBuf(device, ob));
      const e = new Err();
      for (let t = 0; t < n; t++) {
        dequantRow('Q4_K', emb, ids[t], 1536, row);
        for (let i = 0; i < 1536; i++) e.add(got[t * 1536 + i], row[i]);
      }
      log({ kernel: 'get_rows_q4k', case: `n=${n}`, err: e.rel, ok: e.rel < 1e-6 });
      if (BENCH) T('get_rows_q4k (1536)', `n${n}`, await time(enc, () => k.reset()));
      ib.destroy(), ob.destroy();
    }
    eb.destroy();
  }

  // argmax over vocab-sized rows (ties -> lowest index)
  {
    const k = new Argmax(device);
    const N = 107520;
    for (const rows of [1, 8]) {
      const XO = 11, OO = 2;
      const x = new Float32Array(XO + rows * N);
      for (let i = XO; i < x.length; i++) x[i] = randn() * 4;
      const expect: number[] = [];
      for (let r = 0; r < rows; r++) {
        const b = XO + r * N;
        let m: number;
        switch (r) {
          case 1: // tie between two far-apart chunks
            (x[b + 90000] = 50), (x[b + 7000] = 50), (m = 7000);
            break;
          case 2: // tie inside one chunk
            (x[b + 5001] = 50), (x[b + 5000] = 50), (m = 5000);
            break;
          case 3: // last index, with NaN and +inf-free noise
            (x[b + N - 1] = 60), (x[b + 10] = NaN), (m = N - 1);
            break;
          case 4: // all equal
            x.fill(-3, b, b + N), (m = 0);
            break;
          case 5: // -inf everywhere but one
            x.fill(-Infinity, b, b + N), (x[b + 4096] = -1e30), (m = 4096);
            break;
          default:
            m = Math.floor(rand() * N);
            x[b + m] = 40;
        }
        expect.push(m);
      }
      const xb = mkbuf(device, x), ob = mkbuf(device, (OO + rows) * 4);
      k.reset();
      const enc = (p: GPUComputePassEncoder) => k.encode(p, { x: { buffer: xb, offset: XO, stride: N }, rows, n: N, out: { buffer: ob, offset: OO } });
      run(device, enc);
      const got = [...new Uint32Array(await readBuf(device, ob)).slice(OO, OO + rows)];
      const bad = got.filter((g, i) => g !== expect[i]).length;
      log({ kernel: 'argmax', case: `rows=${rows}`, err: bad, got: got.join(','), expect: expect.join(','), ok: bad === 0 });
      if (BENCH) T('argmax (107520)', `rows${rows}`, await time(enc, () => k.reset()));
      xb.destroy(), ob.destroy();
    }
  }
  wbuf.destroy();
  return timings;
}

// Readback: values produced by an argmax at the end of heavy GPU work must come back right (i.e.
// the read waits for everything submitted before it). Also times the read itself.
async function testReadback(device: GPUDevice, forceMap: boolean) {
  const rb = await Readback.create(device, 64, forceMap);
  const am = new Argmax(device);
  const sw = new SwiGlu(device, 512);
  const N = 107520, ROWS = 8;
  const xb = device.createBuffer({ size: ROWS * N * 4, usage: S });
  const ids = device.createBuffer({ size: 256, usage: S });
  const ub = device.createBuffer({ size: 512 * 12288 * 4, usage: S });
  const gb = device.createBuffer({ size: 512 * 6144 * 4, usage: S });
  const x = new Float32Array(ROWS * N);
  let bad = 0, iters = 0;
  const heavyMs: number[] = [], lightMs: number[] = [];
  for (const heavy of [true, false])
    for (let it = 0; it < (heavy ? 6 : 30); it++) {
      for (let i = 0; i < x.length; i += 97) x[i] = rand();
      const expect = Array.from({ length: ROWS }, () => Math.floor(rand() * N));
      for (let r = 0; r < ROWS; r++) x[r * N + expect[r]] = 2 + it;
      device.queue.writeBuffer(xb, 0, x);
      am.reset(), sw.reset();
      const e = device.createCommandEncoder();
      const p = e.beginComputePass();
      if (heavy) for (let i = 0; i < 100; i++) sw.encode(p, { u: { buffer: ub }, g: { buffer: gb }, n: 512, ff: 6144 });
      am.encode(p, { x: { buffer: xb }, rows: ROWS, n: N, out: { buffer: ids, offset: 4 } });
      rb.encode(p, ids, 4, ROWS);
      p.end();
      rb.resolve(e);
      const t0 = performance.now();
      device.queue.submit([e.finish()]);
      const got = rb.sync ? rb.read() : await rb.readAsync();
      (heavy ? heavyMs : lightMs).push(performance.now() - t0);
      iters++;
      if (got.some((g, i) => g !== expect[i])) bad++;
      for (let r = 0; r < ROWS; r++) x[r * N + expect[r]] = 0;
    }
  // pure readback latency: tiny work only
  const pure: number[] = [];
  for (let it = 0; it < 30; it++) {
    const v = Uint32Array.from({ length: 8 }, () => Math.floor(rand() * 2 ** 24));
    device.queue.writeBuffer(ids, 0, v);
    const e = device.createCommandEncoder();
    const p = e.beginComputePass();
    rb.encode(p, ids, 0, 8);
    p.end();
    rb.resolve(e);
    const t0 = performance.now();
    device.queue.submit([e.finish()]);
    const got = rb.sync ? rb.read() : await rb.readAsync();
    pure.push(performance.now() - t0);
    iters++;
    if (got.some((g, i) => g !== v[i])) bad++;
  }
  for (const b of [xb, ids, ub, gb]) b.destroy();
  rb.destroy();
  const med = (a: number[]) => +[...a].sort((p, q) => p - q)[a.length >> 1].toFixed(2);
  return { mode: rb.mode, iters, bad, ok: bad === 0, heavyMs: med(heavyMs), argmaxMs: med(lightMs), pureMs: med(pure) };
}

// ---- entry points ---------------------------------------------------------------------------------

async function workerMain() {
  const { device, adapter } = await getDevice();
  let gpuError = '';
  device.addEventListener('uncapturederror', (e) => (gpuError ||= (e as GPUUncapturedErrorEvent).error.message));
  const canvas = await testReadback(device, false);
  const map = await testReadback(device, true);
  postMessage({ adapter, canvas, map, gpuError });
}

async function pageMain() {
  const $ = (id: string) => document.getElementById(id)!;
  const { device, ts, adapter } = await getDevice();
  let gpuError = '';
  device.addEventListener('uncapturederror', (e) => (gpuError ||= (e as GPUUncapturedErrorEvent).error.message));
  const devInfo = { adapter, mobile: MOBILE, fallback: FALLBACK, timestamps: ts, features: [...device.features].join(',') || '(none)', maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize };
  $('dev').textContent = JSON.stringify(devInfo);
  const table = $('out') as HTMLTableElement;
  table.innerHTML = '<tr><th>kernel</th><th>case</th><th>err</th><th>ok</th></tr>';
  const rows: Row[] = [];
  const log = (r: Row) => {
    rows.push(r);
    const tr = table.insertRow();
    tr.innerHTML = `<td>${r.kernel}</td><td>${r.case}</td><td>${typeof r.err === 'number' ? r.err.toExponential(2) : r.err}</td><td class="${r.ok ? '' : 'ng'}">${r.ok ? 'OK' : 'NG'}</td>`;
    $('status').textContent = `${r.kernel} ${r.case}…`;
  };
  const timings = await testKernels(device, ts, log);

  $('status').textContent = 'readback…';
  const rbCanvas = await testReadback(device, false);
  const rbMap = await testReadback(device, true);
  log({ kernel: 'readback', case: `page ${rbCanvas.mode}`, err: rbCanvas.bad, ok: rbCanvas.ok && rbCanvas.mode === 'canvas' });
  log({ kernel: 'readback', case: 'page map', err: rbMap.bad, ok: rbMap.ok });

  let worker: unknown = null;
  if (q.get('worker') !== '0') {
    $('status').textContent = 'readback in a worker…';
    const w = new Worker(`/kernels.js${location.search ? location.search + '&' : '?'}inworker=1`, { type: 'module' });
    worker = await new Promise((res) => {
      w.onmessage = (e) => res(e.data);
      w.onerror = (e) => res({ error: e.message });
    });
    w.terminate();
    const wr = worker as { canvas?: { mode: string; ok: boolean; bad: number }; map?: { ok: boolean; bad: number }; error?: string; gpuError?: string };
    log({ kernel: 'readback', case: `worker ${wr.canvas?.mode}`, err: wr.canvas?.bad ?? NaN, ok: !!wr.canvas?.ok && wr.canvas.mode === 'canvas' && !wr.gpuError });
    log({ kernel: 'readback', case: 'worker map', err: wr.map?.bad ?? NaN, ok: !!wr.map?.ok && !wr.gpuError });
  }
  const ok = rows.every((r) => r.ok) && !gpuError;
  $('status').textContent = gpuError ? `GPU error: ${gpuError}` : ok ? 'all OK' : 'FAILED';
  $('timings').textContent = JSON.stringify({ timingsUs: timings, readback: { canvas: rbCanvas, map: rbMap, worker } }, null, 1);
  (globalThis as any).__result = { ok, device: devInfo, gpuError, rows, timingsUs: timings, readback: { canvas: rbCanvas, map: rbMap, worker } };
}

if (IS_WORKER)
  workerMain().catch((e) => postMessage({ error: String(e?.stack ?? e) }));
else
  pageMain().catch((e) => {
    document.getElementById('status')!.textContent = String(e);
    (globalThis as any).__result = { error: String(e?.stack ?? e) };
  });
