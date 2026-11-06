// Browser test for wgsl/mul_mat_vec_k.wgsl on real PLaMo weights: checks the result against ggml's
// dequantization (quant-ref.ts, f64) and times the kernel.
//
// URL params:
//   mobile=1    request the device with WebGPU's default limits and no optional features — the
//               baseline every implementation (phones included) must support
//   dp4a=1      quantize the input to q8_1 first and use the kernel's DP4A path
//   cols=1,2,4,8   lanes=8   rows=1   tensors=a,b,...   rep=50 (dispatches per timing)   bench=0
import { dequantRow, f16, q4kMins } from '../quant-ref';

type T = { name: string; dims: number[]; type: string; bytes: number };
const q = new URLSearchParams(location.search);
const MOBILE = q.get('mobile') === '1';
const COLS = (q.get('cols') ?? '1,2,4,8').split(',').map(Number);
const LANES = (q.get('lanes') ?? '8').split(',').map(Number);
const ROWS = (q.get('rows') ?? '1').split(',').map(Number);
const REP = +(q.get('rep') ?? 50);
const BENCH = q.get('bench') !== '0';
const DP4A = q.get('dp4a') === '1';
const TENSORS = (
  q.get('tensors') ??
  'blk.0.attn_qkv.weight,blk.2.attn_qkv.weight,blk.0.attn_output.weight,blk.0.ffn_up.weight,blk.0.ffn_down.weight,blk.2.ffn_down.weight,output.weight'
).split(',');
const $ = (id: string) => document.getElementById(id)!;

// ggml's WGSL preprocessor subset: #ifdef/#endif and NAME=value substitution.
function preprocess(src: string, defs: Record<string, string | true>) {
  const out: string[] = [];
  const stack: boolean[] = [];
  for (const line of src.split('\n')) {
    const m = line.match(/^#(ifdef|ifndef|endif|else)\b\s*(\w*)/);
    if (m) {
      if (m[1] === 'ifdef') stack.push(m[2] in defs);
      else if (m[1] === 'ifndef') stack.push(!(m[2] in defs));
      else if (m[1] === 'else') stack.push(!stack.pop());
      else stack.pop();
      continue;
    }
    if (stack.every(Boolean)) out.push(line);
  }
  let s = out.join('\n');
  for (const [k, v] of Object.entries(defs)) if (v !== true) s = s.replace(new RegExp(`\\b${k}\\b`, 'g'), v);
  return s;
}

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function main() {
  // fallback=1: the browser's software adapter (SwiftShader in Chrome)
  const adapter = await navigator.gpu.requestAdapter(q.get('fallback') === '1' ? { forceFallbackAdapter: true } : {});
  if (!adapter) throw new Error('no WebGPU adapter');
  const ts = !MOBILE && adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice(
    MOBILE
      ? {}
      : {
          requiredFeatures: ts ? ['timestamp-query'] : [],
          requiredLimits: {
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
          },
        },
  );
  let gpuError = '';
  device.addEventListener('uncapturederror', (e) => (gpuError ||= (e as GPUUncapturedErrorEvent).error.message));
  const info = adapter.info;
  const L = device.limits;
  const devInfo = {
    adapter: `${info.vendor} ${info.architecture} ${info.description}`.trim(),
    mobileLimits: MOBILE,
    features: [...device.features].join(',') || '(none)',
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    viewport: `${innerWidth}x${innerHeight}`,
    packed4x8: navigator.gpu.wgslLanguageFeatures.has('packed_4x8_integer_dot_product'),
    dp4a: DP4A,
  };
  $('dev').textContent = JSON.stringify(devInfo);

  const src = await (await fetch('/wgsl/mul_mat_vec_k.wgsl')).text();
  const pipes = new Map<string, GPUComputePipeline>();
  const pipeline = (type: string, cols: number, lanes: number, rows: number) => {
    const key = `${type}/${cols}/${lanes}/${rows}`;
    if (!pipes.has(key)) {
      // kernel width: 1, 4 or 8 columns (extra columns are computed on a copy and discarded)
      const width: Record<string, true> = cols === 1 ? {} : cols <= 4 ? { MULTI: true } : { MULTI: true, COLS8: true };
      const rowDefs: Record<string, true> = rows === 1 ? {} : rows === 2 ? { ROWS2: true } : { ROWS2: true, ROWS4: true };
      const code = preprocess(src, { [type]: true, ...width, ...rowDefs, ...(DP4A ? { DP4A: true as const } : {}), LANES: `${lanes}u` });
      pipes.set(key, device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } }));
    }
    return pipes.get(key)!;
  };

  const qpipe = DP4A
    ? device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: await (await fetch('/wgsl/quantize_q8_1.wgsl')).text() }), entryPoint: 'main' } })
    : null;

  // compile=1: only time shader compilation of the variants ggml uses (cold, one at a time)
  if (q.get('compile') === '1') {
    const times: Record<string, number> = {};
    for (const type of ['Q4_K', 'Q6_K'])
      for (const dp4a of [false, true])
        for (const cols of [1, 4, 8])
          for (const lanes of [8, 16])
            for (const rows of dp4a ? [1, 2] : [1, 2, 4]) {
              const width: Record<string, true> = cols === 1 ? {} : cols <= 4 ? { MULTI: true } : { MULTI: true, COLS8: true };
              const rowDefs: Record<string, true> = rows === 1 ? {} : rows === 2 ? { ROWS2: true } : { ROWS2: true, ROWS4: true };
              const code = preprocess(src, { [type]: true, ...width, ...rowDefs, ...(dp4a ? { DP4A: true as const } : {}), LANES: `${lanes}u` });
              const t0 = performance.now();
              await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
              times[`${type}${dp4a ? '/dp4a' : ''}/c${cols}/l${lanes}/r${rows}`] = Math.round(performance.now() - t0);
            }
    (window as any).__result = { device: devInfo, gpuError, rows: [], compile: times };
    $('status').textContent = JSON.stringify(times);
    return;
  }

  const meta: { tensors: T[] } = await (await fetch('/meta')).json();
  const rows: Record<string, unknown>[] = [];
  const table = $('out') as HTMLTableElement;
  table.innerHTML = '<tr><th>tensor</th><th>type</th><th>K×N</th><th>cols</th><th>lanes</th><th>max err / rms</th><th>vs exact x</th><th>ok</th><th>µs/call</th><th>GB/s</th></tr>';

  for (const name of TENSORS) {
    const t = meta.tensors.find((t) => t.name === name)!;
    const [K, N] = t.dims;
    const type = t.type as 'Q4_K' | 'Q6_K';
    $('status').textContent = `loading ${name} (${(t.bytes / 1e6).toFixed(0)} MB)…`;
    const w = new Uint8Array(await (await fetch(`/tensor/${encodeURIComponent(name)}`)).arrayBuffer());
    const wbuf = device.createBuffer({ size: Math.ceil(t.bytes / 4) * 4 + 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(wbuf, 0, w.buffer, w.byteOffset, Math.floor(t.bytes / 4) * 4);
    if (t.bytes % 4) device.queue.writeBuffer(wbuf, Math.floor(t.bytes / 4) * 4, new Uint8Array([...w.subarray(t.bytes - (t.bytes % 4)), 0, 0, 0, 0].slice(0, 4)));

    // Split the rows into bindings no larger than maxStorageBufferBindingSize (128 MiB by default;
    // output.weight is 135 MB), each starting at a 256-byte aligned offset.
    const rowBytes = (K / 256) * (type === 'Q4_K' ? 144 : 210);
    const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
    const unit = 256 / gcd(rowBytes, 256);
    const perChunk = Math.min(N, Math.floor(Math.floor(L.maxStorageBufferBindingSize / rowBytes) / unit) * unit);
    const chunks: { r0: number; n: number }[] = [];
    for (let r0 = 0; r0 < N; r0 += perChunk) chunks.push({ r0, n: Math.min(perChunk, N - r0) });

    // reference rows: all, or a spread of 4096 for the big output matrix
    const check = N <= 16384 ? Array.from({ length: N }, (_, i) => i) : Array.from({ length: 4096 }, (_, i) => Math.floor((i * N) / 4096));
    const wrow = new Float64Array(K);
    const deq = new Map<number, Float64Array>();
    for (const r of check) {
      dequantRow(type, w, r, K, wrow);
      deq.set(r, wrow.slice());
    }

    for (const cols of COLS) {
      const rand = rng(cols * 7919 + K);
      const x = new Float32Array(cols * K);
      for (let i = 0; i < x.length; i++) x[i] = Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
      const xbuf = device.createBuffer({ size: x.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(xbuf, 0, x);

      // DP4A: quantize on the GPU and read back what the kernel will see (x' = d * q)
      let qbuf: GPUBuffer | null = null, quantUs = NaN;
      let xk = x; // the input the kernel works on
      let qs: Float64Array | null = null; // DP4A: the f16 d*sum(q) stored per 32-value block
      if (qpipe) {
        const nb = (cols * K) / 32;
        qbuf = device.createBuffer({ size: nb * 36, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const qu = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(qu, 0, new Uint32Array([0, K, K, cols]));
        const qbg = device.createBindGroup({ layout: qpipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: xbuf } }, { binding: 1, resource: { buffer: qbuf } }, { binding: 2, resource: { buffer: qu } }] });
        const qrb = device.createBuffer({ size: qbuf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const e = device.createCommandEncoder(), p = e.beginComputePass();
        p.setPipeline(qpipe), p.setBindGroup(0, qbg), p.dispatchWorkgroups(Math.ceil(nb / 64)), p.end();
        e.copyBufferToBuffer(qbuf, 0, qrb, 0, qbuf.size);
        const t0 = performance.now();
        device.queue.submit([e.finish()]);
        await qrb.mapAsync(GPUMapMode.READ);
        quantUs = (performance.now() - t0) * 1e3;
        const qw = new Uint32Array(qrb.getMappedRange().slice(0));
        qrb.unmap();
        xk = new Float32Array(cols * K);
        qs = new Float64Array(nb);
        for (let b = 0; b < nb; b++) {
          qs[b] = f16(qw[b * 9] >>> 16);
          const d = f16(qw[b * 9] & 0xffff);
          for (let i = 0; i < 32; i++) xk[b * 32 + i] = d * ((qw[b * 9 + 1 + (i >> 2)] << (24 - 8 * (i & 3))) >> 24);
        }
      }
      // With q8_1 input the kernel applies a Q4_K sub-block's min to the stored f16 d*sum(q) rather
      // than to the sum of the dequantized inputs; mirror that so the check is exact.
      const mins = new Float64Array(K / 32);
      const reference = (xs: Float32Array, blockSums: Float64Array | null) => {
        const ref = new Map<number, number[]>();
        let ss = 0;
        for (const r of check) {
          const wr = deq.get(r)!;
          if (blockSums && type === 'Q4_K') q4kMins(w, r, K, mins);
          const ys: number[] = [];
          for (let c = 0; c < cols; c++) {
            let s = 0;
            for (let k = 0; k < K; k++) s += wr[k] * xs[c * K + k];
            if (blockSums && type === 'Q4_K')
              for (let b = 0; b < K / 32; b++) {
                let sx = 0;
                for (let i = 0; i < 32; i++) sx += xs[c * K + b * 32 + i];
                s += mins[b] * (sx - blockSums[c * (K / 32) + b]);
              }
            ys.push(s);
            ss += s * s;
          }
          ref.set(r, ys);
        }
        return { ref, rms: Math.sqrt(ss / (check.length * cols)) };
      };
      const exact = reference(x, null);
      const { ref, rms } = qpipe ? reference(xk, qs) : exact;

      for (const lanes of LANES) for (const rowsPer of ROWS) {
        if (64 % lanes) continue;
        const pipe = pipeline(type, cols, lanes, rowsPer);
        const dbuf = device.createBuffer({ size: cols * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const binds = chunks.map(({ r0, n }) => {
          const p = new Uint32Array([0, 0, r0 * cols, n, cols, K, K / 256, K, 0, 0, 0, 0, 1, 1, 1, 1]);
          const ubuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(ubuf, 0, p);
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: wbuf, offset: r0 * rowBytes, size: Math.min(wbuf.size - r0 * rowBytes, n * rowBytes + 4) } },
              { binding: 1, resource: { buffer: qbuf ?? xbuf } },
              { binding: 2, resource: { buffer: dbuf } },
              { binding: 3, resource: { buffer: ubuf } },
            ],
          });
          const wgs = Math.ceil(n / ((64 / lanes) * rowsPer));
          const gx = Math.min(wgs, 65535);
          return { bg, gx, gy: Math.ceil(wgs / gx) };
        });
        const encode = (pass: GPUComputePassEncoder, times: number) => {
          pass.setPipeline(pipe);
          for (let i = 0; i < times; i++) for (const b of binds) pass.setBindGroup(0, b.bg), pass.dispatchWorkgroups(b.gx, b.gy);
        };
        // run once and read back
        const rb = device.createBuffer({ size: dbuf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        let e = device.createCommandEncoder();
        let pass = e.beginComputePass();
        encode(pass, 1);
        pass.end();
        e.copyBufferToBuffer(dbuf, 0, rb, 0, dbuf.size);
        device.queue.submit([e.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const y = new Float32Array(rb.getMappedRange().slice(0));
        rb.unmap();
        let maxErr = 0, maxErrExact = 0;
        for (const r of check) {
          const ch = chunks.find((c) => r >= c.r0 && r < c.r0 + c.n)!;
          for (let c = 0; c < cols; c++) {
            const got = y[ch.r0 * cols + c * ch.n + (r - ch.r0)];
            maxErr = Math.max(maxErr, Number.isFinite(got) ? Math.abs(got - ref.get(r)![c]) : Infinity);
            maxErrExact = Math.max(maxErrExact, Number.isFinite(got) ? Math.abs(got - exact.ref.get(r)![c]) : Infinity);
          }
        }
        // f32 input: against the exact product. DP4A: against the product with the quantized input
        // (what the kernel computes); errExact shows what quantizing the input costs.
        const err = maxErr / rms, errExact = maxErrExact / exact.rms;

        let us = NaN;
        if (BENCH) {
          if (ts) {
            const qs = device.createQuerySet({ type: 'timestamp', count: 2 });
            const qb = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
            const qr = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            const best: number[] = [];
            for (let it = 0; it < 3; it++) {
              e = device.createCommandEncoder();
              pass = e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
              encode(pass, REP);
              pass.end();
              e.resolveQuerySet(qs, 0, 2, qb, 0);
              e.copyBufferToBuffer(qb, 0, qr, 0, 16);
              device.queue.submit([e.finish()]);
              await qr.mapAsync(GPUMapMode.READ);
              const [a, b] = new BigInt64Array(qr.getMappedRange());
              best.push(Number(b - a) / 1e3 / REP);
              qr.unmap();
            }
            us = Math.min(...best);
          } else {
            const best: number[] = [];
            for (let it = 0; it < 3; it++) {
              e = device.createCommandEncoder();
              pass = e.beginComputePass();
              encode(pass, REP);
              pass.end();
              const t0 = performance.now();
              device.queue.submit([e.finish()]);
              await device.queue.onSubmittedWorkDone();
              best.push(((performance.now() - t0) * 1e3) / REP);
            }
            us = Math.min(...best);
          }
        }
        const row = { tensor: name, type, K, N, cols, lanes, rows: rowsPer, chunks: chunks.length, err, errExact, quantUs, ok: err < 1e-4 && !gpuError, us, gbps: t.bytes / (us * 1e3) };
        rows.push(row);
        const tr = table.insertRow();
        tr.innerHTML = `<td>${name.replace('.weight', '')}</td><td>${type}</td><td>${K}×${N}${chunks.length > 1 ? ` (${chunks.length} bindings)` : ''}</td><td>${cols}</td><td>${lanes}×${rowsPer}</td><td>${err.toExponential(1)}</td><td>${errExact.toExponential(1)}</td><td class="${row.ok ? '' : 'ng'}">${row.ok ? 'OK' : 'NG'}</td><td>${us.toFixed(1)}</td><td>${row.gbps.toFixed(0)}</td>`;
        dbuf.destroy();
      }
      xbuf.destroy();
      qbuf?.destroy();
    }
    wbuf.destroy();
  }
  $('status').textContent = gpuError ? `GPU error: ${gpuError}` : 'done';
  (window as any).__result = { device: devInfo, gpuError, rows };
}

main().catch((e) => {
  $('status').textContent = String(e);
  (window as any).__result = { error: String(e?.stack ?? e) };
});
