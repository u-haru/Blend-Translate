// Browser test for kernels/attention.ts (wgsl/kv_write.wgsl, attention.wgsl, attention_combine.wgsl):
// random q/k/v, the cache history written with kv_write (as the engine does, ring wrap included),
// then kv_write + attention for the case's tokens in one pass, checked against a CPU f64
// reference that rounds K/V to f16 like the cache does. Then timings.
//
// URL params:
//   mobile=1     default limits, no features      fallback=1   software adapter (SwiftShader)
//   bench=0      skip timings    rep=50           cases=substr,substr / benches=substr,... (filter by name)
//   minkeys=64  target=1024  splits=N (force)     attention split heuristic knobs
import { Attention, HEAD_DIM, HEADS, KvWrite } from '../kernels/attention';

const q = new URLSearchParams(location.search);
const MOBILE = q.get('mobile') === '1';
const BENCH = q.get('bench') !== '0';
const REP = Math.min(+(q.get('rep') ?? 50), 200);
const CASES = q.get('cases')?.split(',');
const BENCHES = q.get('benches')?.split(',');
const FORCE_SPLITS = q.get('splits') ? +q.get('splits')! : undefined;
const OPTS = { minKeysPerSplit: +(q.get('minkeys') ?? 64), targetWorkgroups: +(q.get('target') ?? 1024) };
const $ = (id: string) => document.getElementById(id)!;

const QKV = 2304, QW = HEADS * HEAD_DIM, SLOTS = 8, WINDOW = 2048, CTX = 4096;
const SCALE = 1 / Math.sqrt(HEAD_DIM);

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const normal = (r: () => number) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

// f32 -> nearest f16 (ties to even), as a number
function f16round(x: number) {
  const a = Math.abs(x);
  if (a === 0 || !Number.isFinite(a)) return x;
  if (a >= 65520) return Math.sign(x) * Infinity;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--;
  else if (2 ** (e + 1) <= a) e++;
  const ulp = 2 ** (Math.max(e, -14) - 10);
  const r = a / ulp;
  let f = Math.floor(r);
  const d = r - f;
  if (d > 0.5 || (d === 0.5 && f % 2 === 1)) f++;
  return Math.sign(x) * f * ulp;
}

type Case = { name: string; full: boolean; ring: number; tokens: [number, number][]; expectFail?: boolean };
const dec = (name: string, full: boolean, ring: number, tokens: [number, number][]): Case => ({ name, full, ring, tokens });
const pre = (name: string, full: boolean, ring: number, slot: number, p0: number, n: number, expectFail = false): Case => ({
  name,
  full,
  ring,
  tokens: Array.from({ length: n }, (_, i) => [slot, p0 + i] as [number, number]),
  expectFail,
});
const MIX8: [number, number][] = [[0, 0], [1, 1], [2, 2047], [3, 2048], [4, 2049], [5, 3000], [6, 4095], [7, 1000]];
const ALL: Case[] = [
  dec('decode n=1 pos 0, window', false, 2048, [[3, 0]]),
  dec('decode n=1 pos 4095, window', false, 2048, [[5, 4095]]),
  dec('decode n=3 mixed, window', false, 2048, [[0, 1], [5, 2047], [2, 2048]]),
  dec('decode n=8 mixed, window', false, 2048, MIX8),
  dec('decode n=8 mixed, window ring 2560', false, 2560, MIX8),
  dec('decode n=1 pos 4095, full', true, CTX, [[5, 4095]]),
  dec('decode n=3 mixed, full', true, CTX, [[0, 1], [5, 2047], [2, 2049]]),
  dec('decode n=8 mixed, full', true, CTX, MIX8),
  pre('prefill n=1 @0, window', false, 2560, 2, 0, 1),
  pre('prefill n=17 @0, window', false, 2560, 2, 0, 17),
  pre('prefill n=300 @0, window', false, 2560, 2, 0, 300),
  pre('prefill n=17 @40 (after cache), window', false, 2560, 6, 40, 17),
  pre('prefill n=300 @1900 (crosses window 2048), window ring 2560', false, 2560, 1, 1900, 300),
  pre('prefill n=300 @2400 (crosses ring wrap 2560), window ring 2560', false, 2560, 7, 2400, 300),
  pre('prefill n=17 @3000, window ring 2560', false, 2560, 4, 3000, 17),
  pre('prefill n=17 @0, full', true, CTX, 3, 0, 17),
  pre('prefill n=300 @1900, full', true, CTX, 0, 1900, 300),
  pre('prefill n=300 @3796 (to 4095), full', true, CTX, 5, 3796, 300),
  // documents the ring-size requirement: ring 2048 + kv_write of the chunk first clobbers keys
  pre('EXPECTED FAIL: prefill n=300 @1900, window ring 2048', false, 2048, 1, 1900, 300, true),
];

async function main() {
  const adapter = await navigator.gpu.requestAdapter(q.get('fallback') === '1' ? { forceFallbackAdapter: true } : {});
  if (!adapter) throw new Error('no WebGPU adapter');
  const ts = !MOBILE && adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice(MOBILE ? {} : { requiredFeatures: ts ? ['timestamp-query'] : [] });
  let gpuError = '';
  device.addEventListener('uncapturederror', (e) => (gpuError ||= (e as GPUUncapturedErrorEvent).error.message));
  const info = adapter.info;
  const devInfo = {
    adapter: `${info.vendor} ${info.architecture} ${info.description}`.trim(),
    mobileLimits: MOBILE,
    features: [...device.features].join(',') || '(none)',
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
  };
  $('dev').textContent = JSON.stringify(devInfo);

  const kv = new KvWrite(device);
  const attn = new Attention(device, { ...OPTS, uniformSlots: 256 });
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const buf = (size: number, usage = S) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
  const read = async (src: GPUBuffer, size: number) => {
    const rb = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(src, 0, rb, 0, size);
    device.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = rb.getMappedRange().slice(0);
    rb.unmap();
    rb.destroy();
    return out;
  };
  const visible = (full: boolean, p: number) => (full ? p + 1 : Math.min(p + 1, WINDOW));
  const f16 = (h: number) => {
    const e = (h >> 10) & 31, m = h & 1023, sg = h & 0x8000 ? -1 : 1;
    return sg * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
  };
  // The reference uses the halves the GPU's pack2x16float produces (its rounding mode is the
  // implementation's: NVIDIA/D3D was seen 1 ulp off round-to-nearest), obtained by kv_write itself
  // into a scratch cache with one row per position.
  const gpuF16 = async (a: Float32Array) => {
    const P = a.length / 256;
    const src = buf(a.byteLength), meta = buf(P * 8), kc = buf(P * 256), vc = buf(P * 256);
    device.queue.writeBuffer(src, 0, a);
    device.queue.writeBuffer(meta, 0, Uint32Array.from({ length: 2 * P }, (_, i) => (i & 1 ? i >> 1 : 0)));
    kv.reset();
    const e = device.createCommandEncoder(), pass = e.beginComputePass();
    kv.encode(pass, { n: P, src, stride: 256, kOff: 0, vOff: 128, meta, kCache: kc, vCache: vc, ring: P, rows: P });
    pass.end();
    device.queue.submit([e.finish()]);
    const k = new Uint16Array(await read(kc, P * 256)), v = new Uint16Array(await read(vc, P * 256));
    const out = new Float64Array(a.length);
    for (let p = 0; p < P; p++)
      for (let i = 0; i < 128; i++) (out[p * 256 + i] = f16(k[p * 128 + i])), (out[p * 256 + 128 + i] = f16(v[p * 128 + i]));
    for (const b of [src, meta, kc, vc]) b.destroy();
    return out;
  };
  // largest distance (in f16 ulps) between the GPU's halves and round-to-nearest-even
  const ulpDiff = (a: Float32Array, h: Float64Array) => {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
      const r = f16round(a[i]);
      const ulp = 2 ** (Math.max(Math.floor(Math.log2(Math.abs(r) || 1e-30)), -14) - 10);
      m = Math.max(m, Math.abs(h[i] - r) / ulp);
    }
    return m;
  };

  const rows: Record<string, unknown>[] = [];
  const table = $('out') as HTMLTableElement;
  table.innerHTML = '<tr><th>case</th><th>n</th><th>splits</th><th>max abs err</th><th>max |ref|</th><th>kv_write err</th><th>f16 ulps vs RNE</th><th>ok</th></tr>';

  for (const [ci, c] of ALL.entries()) {
    if (CASES && !CASES.some((s) => c.name.includes(s))) continue;
    $('status').textContent = `running ${c.name}…`;
    const rowsPer = c.full ? CTX : c.ring;
    const ring = c.full ? CTX : c.ring;
    const window = c.full ? 0 : WINDOW;
    const n = c.tokens.length;
    const kCache = buf(SLOTS * rowsPer * 256), vCache = buf(SLOTS * rowsPer * 256);

    // per slot: raw f32 k|v (256 floats) for positions 0..max pos, f16-rounded copy for the reference
    let ulps = 0;
    const raw = new Map<number, Float32Array>(), rnd = new Map<number, Float64Array>(), hist = new Map<number, number>();
    for (const [s, p] of c.tokens) hist.set(s, Math.min(hist.get(s) ?? Infinity, p));
    for (const s of hist.keys()) {
      const maxPos = Math.max(...c.tokens.filter((t) => t[0] === s).map((t) => t[1]));
      const r = rng(ci * 1000 + s + 1);
      const a = new Float32Array((maxPos + 1) * 256);
      for (let i = 0; i < a.length; i++) a[i] = normal(r);
      raw.set(s, a);
      rnd.set(s, await gpuF16(a));
      ulps = Math.max(ulps, ulpDiff(a, rnd.get(s)!));
    }

    // history (positions before the case's tokens), stride-256 rows, chunks of 512, one submit each
    const CH = 512;
    const hsrc = buf(CH * 256 * 4), hmeta = buf(CH * 8);
    for (const [s, h] of hist) {
      for (let p0 = 0; p0 < h; p0 += CH) {
        const m = Math.min(CH, h - p0);
        device.queue.writeBuffer(hsrc, 0, raw.get(s)!, p0 * 256, m * 256);
        device.queue.writeBuffer(hmeta, 0, Uint32Array.from({ length: 2 * m }, (_, i) => (i & 1 ? p0 + (i >> 1) : s)));
        kv.reset();
        const e = device.createCommandEncoder(), pass = e.beginComputePass();
        kv.encode(pass, { n: m, src: hsrc, stride: 256, kOff: 0, vOff: 128, meta: hmeta, kCache, vCache, ring, rows: rowsPer });
        pass.end();
        device.queue.submit([e.finish()]);
      }
    }

    // the case's tokens: q random (x2 for peakier softmax), k/v from the slot's raw data
    const r = rng(ci * 7 + 12345);
    const qkv = new Float32Array(n * QKV);
    for (const [t, [s, p]] of c.tokens.entries()) {
      for (let i = 0; i < QW; i++) qkv[t * QKV + i] = 2 * normal(r);
      qkv.set(raw.get(s)!.subarray(p * 256, p * 256 + 256), t * QKV + QW);
    }
    const qkvBuf = buf(qkv.byteLength), metaBuf = buf(n * 8), outBuf = buf(n * QW * 4);
    device.queue.writeBuffer(qkvBuf, 0, qkv);
    device.queue.writeBuffer(metaBuf, 0, Uint32Array.from(c.tokens.flat()));
    const maxKeys = Math.max(...c.tokens.map(([, p]) => visible(c.full, p)));
    const splits = FORCE_SPLITS ?? attn.splitsFor(n, maxKeys);
    kv.reset();
    attn.reset();
    const e = device.createCommandEncoder(), pass = e.beginComputePass();
    kv.encode(pass, { n, src: qkvBuf, meta: metaBuf, kCache, vCache, ring, rows: rowsPer });
    attn.encode(pass, { n, window, qkv: qkvBuf, meta: metaBuf, kCache, vCache, ring, rows: rowsPer, out: outBuf, maxKeys, splits });
    pass.end();
    device.queue.submit([e.finish()]);
    const out = new Float32Array(await read(outBuf, n * QW * 4));
    const kc = new Uint32Array(await read(kCache, kCache.size)), vc = new Uint32Array(await read(vCache, vCache.size));

    // kv_write check: the case tokens' rows hold f16(k), f16(v) (unless clobbered by a later token)
    let kvErr = 0;
    const lastAt = new Map<string, number>();
    for (const [t, [s, p]] of c.tokens.entries()) lastAt.set(`${s}/${p % ring}`, t);
    for (const [t, [s, p]] of c.tokens.entries()) {
      if (lastAt.get(`${s}/${p % ring}`) !== t) continue;
      const row = (s * rowsPer + (p % ring)) * 64;
      for (let i = 0; i < 128; i++) {
        const ref = rnd.get(s)!, w = i >> 1, sh = (i & 1) * 16;
        kvErr = Math.max(kvErr, Math.abs(f16((kc[row + w] >>> sh) & 0xffff) - ref[p * 256 + i]), Math.abs(f16((vc[row + w] >>> sh) & 0xffff) - ref[p * 256 + 128 + i]));
      }
    }

    // reference: f64, q as stored (f32), K/V f16-rounded
    let maxErr = 0, maxRef = 0;
    const sc = new Float64Array(CTX);
    for (const [t, [s, p]] of c.tokens.entries()) {
      const kvr = rnd.get(s)!;
      const lo = c.full ? 0 : Math.max(0, p - WINDOW + 1);
      for (let h = 0; h < HEADS; h++) {
        const qo = t * QKV + h * HEAD_DIM;
        let mx = -Infinity;
        for (let k = lo; k <= p; k++) {
          let d = 0;
          for (let i = 0; i < HEAD_DIM; i++) d += qkv[qo + i] * kvr[k * 256 + i];
          sc[k - lo] = d * SCALE;
          mx = Math.max(mx, sc[k - lo]);
        }
        let sum = 0;
        for (let k = 0; k <= p - lo; k++) sum += sc[k] = Math.exp(sc[k] - mx);
        for (let i = 0; i < HEAD_DIM; i++) {
          let o = 0;
          for (let k = lo; k <= p; k++) o += sc[k - lo] * kvr[k * 256 + 128 + i];
          o /= sum;
          const got = out[t * QW + h * HEAD_DIM + i];
          maxErr = Math.max(maxErr, Number.isFinite(got) ? Math.abs(got - o) : Infinity);
          maxRef = Math.max(maxRef, Math.abs(o));
        }
      }
      if (t % 32 === 31) await new Promise((r) => setTimeout(r)); // keep the page responsive
    }
    const pass_ = maxErr < 1e-4 && kvErr === 0 && !gpuError;
    const ok = c.expectFail ? maxErr > 1e-2 && !gpuError : pass_;
    const row = { case: c.name, n, splits, maxErr, maxRef, kvErr, f16UlpsVsRNE: ulps, ok, expectFail: !!c.expectFail };
    rows.push(row);
    const tr = table.insertRow();
    tr.innerHTML = `<td>${c.name}</td><td>${n}</td><td>${splits}</td><td>${maxErr.toExponential(2)}</td><td>${maxRef.toFixed(2)}</td><td>${kvErr.toExponential(1)}</td><td>${ulps}</td><td class="${ok ? '' : 'ng'}">${ok ? (c.expectFail ? 'OK (fails as expected)' : 'OK') : 'NG'}</td>`;
    for (const b of [kCache, vCache, hsrc, hmeta, qkvBuf, metaBuf, outBuf]) b.destroy();
  }

  // timings
  const timings: Record<string, unknown>[] = [];
  if (BENCH) {
    const bt = $('out').parentElement!.appendChild(document.createElement('table'));
    bt.innerHTML = '<tr><th>timing</th><th>splits</th><th>µs/call</th></tr>';
    const time = async (encode: (p: GPUComputePassEncoder) => void) => {
      const best: number[] = [];
      const qs = ts ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
      const qb = buf(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
      for (let it = 0; it < 4; it++) {
        const e = device.createCommandEncoder();
        const p = e.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
        for (let i = 0; i < REP; i++) encode(p);
        p.end();
        if (qs) e.resolveQuerySet(qs, 0, 2, qb, 0);
        const t0 = performance.now();
        device.queue.submit([e.finish()]);
        if (qs) {
          const [a, b] = new BigInt64Array(await read(qb, 16));
          best.push(Number(b - a) / 1e3 / REP);
        } else {
          await device.queue.onSubmittedWorkDone();
          best.push(((performance.now() - t0) * 1e3) / REP);
        }
      }
      return Math.min(...best.slice(1));
    };
    const benches: { name: string; full: boolean; n: number; pos: number; prefill?: boolean; kvOnly?: boolean }[] = [
      { name: 'decode 8 x ctx 1000, window', full: false, n: 8, pos: 999 },
      { name: 'decode 8 x ctx 1000, full', full: true, n: 8, pos: 999 },
      { name: 'decode 8 x ctx 4000, window (2048 keys)', full: false, n: 8, pos: 3999 },
      { name: 'decode 8 x ctx 4000, full', full: true, n: 8, pos: 3999 },
      { name: 'decode 1 x ctx 4000, full', full: true, n: 1, pos: 3999 },
      { name: 'prefill 512 @0', full: true, n: 512, pos: 0, prefill: true },
      { name: 'prefill 512 @1536, window', full: false, n: 512, pos: 1536, prefill: true },
      { name: 'kv_write 8 tokens', full: true, n: 8, pos: 999, kvOnly: true },
      { name: 'kv_write 512 tokens', full: true, n: 512, pos: 0, prefill: true, kvOnly: true },
    ];
    for (const b of benches) {
      if (BENCHES && !BENCHES.some((x) => b.name.includes(x))) continue;
      $('status').textContent = `timing ${b.name}…`;
      const rowsPer = b.full ? CTX : 2560;
      const kCache = buf(SLOTS * rowsPer * 256), vCache = buf(SLOTS * rowsPer * 256);
      const qkv = new Float32Array(b.n * QKV);
      const r = rng(99);
      for (let i = 0; i < qkv.length; i++) qkv[i] = normal(r);
      const qkvBuf = buf(qkv.byteLength), metaBuf = buf(b.n * 8), outBuf = buf(b.n * QW * 4);
      device.queue.writeBuffer(qkvBuf, 0, qkv);
      const meta = Uint32Array.from({ length: 2 * b.n }, (_, i) => (b.prefill ? (i & 1 ? b.pos + (i >> 1) : 0) : i & 1 ? b.pos : i >> 1));
      device.queue.writeBuffer(metaBuf, 0, meta);
      const window = b.full ? 0 : WINDOW;
      const maxKeys = visible(b.full, b.pos + (b.prefill ? b.n - 1 : 0));
      const splits = FORCE_SPLITS ?? attn.splitsFor(b.n, maxKeys);
      const args = { n: b.n, window, qkv: qkvBuf, meta: metaBuf, kCache, vCache, ring: rowsPer, rows: rowsPer, out: outBuf, maxKeys, splits };
      const us = await time((p) => {
        if (b.kvOnly) kv.reset(), kv.encode(p, { n: b.n, src: qkvBuf, meta: metaBuf, kCache, vCache, ring: rowsPer, rows: rowsPer });
        else attn.reset(), attn.encode(p, args);
      });
      timings.push({ name: b.name, splits: b.kvOnly ? '' : splits, us, timestamp: ts });
      const tr = (bt as HTMLTableElement).insertRow();
      tr.innerHTML = `<td>${b.name}</td><td>${b.kvOnly ? '' : splits}</td><td>${us.toFixed(1)}</td>`;
      for (const x of [kCache, vCache, qkvBuf, metaBuf, outBuf]) x.destroy();
    }
  }

  const allOk = rows.every((r) => r.ok) && !gpuError;
  $('status').textContent = gpuError ? `GPU error: ${gpuError}` : allOk ? 'all OK' : 'FAILED';
  (window as any).__result = { device: devInfo, gpuError, allOk, rows, timings };
}

main().catch((e) => {
  $('status').textContent = String(e);
  (window as any).__result = { error: String(e?.stack ?? e) };
});
