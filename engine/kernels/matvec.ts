// Matrix (Q4_K / Q6_K, ggml block layout) × 1..8 activation columns: wgsl/mul_mat_vec_k.wgsl.
// The input is read as f32, or converted first (see Path): to f16 (wgsl/pack_f16.wgsl) or to q8_1
// (wgsl/quantize_q8_1.wgsl).
import matvecSrc from '../wgsl/mul_mat_vec_k.wgsl' with { type: 'text' };
import packSrc from '../wgsl/pack_f16.wgsl' with { type: 'text' };
import quantSrc from '../wgsl/quantize_q8_1.wgsl' with { type: 'text' };
import { BindGroups, grid, pipeline, preprocess, Uniforms } from './common';

export type QType = 'Q4_K' | 'Q6_K';
export const BLOCK_BYTES: Record<QType, number> = { Q4_K: 144, Q6_K: 210 };

// A weight matrix on the GPU: K inputs × N outputs, rows of K/256 blocks. Matrices larger than
// the binding limit are bound in row chunks starting at 256-byte aligned offsets.
export class Weight {
  readonly rowBytes: number;
  readonly chunks: { row0: number; rows: number; offset: number; size: number }[] = [];
  constructor(readonly buffer: GPUBuffer, readonly type: QType, readonly k: number, readonly n: number, maxBinding: number) {
    this.rowBytes = (k / 256) * BLOCK_BYTES[type];
    const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
    const unit = 256 / gcd(this.rowBytes, 256);
    // +4: Q6_K reads may touch the word after a row's last block
    const per = Math.min(n, Math.floor(Math.floor((maxBinding - 4) / this.rowBytes) / unit) * unit);
    for (let row0 = 0; row0 < n; row0 += per) {
      const rows = Math.min(per, n - row0);
      const offset = row0 * this.rowBytes;
      this.chunks.push({ row0, rows, offset, size: Math.min(buffer.size - offset, rows * this.rowBytes + 4) });
    }
  }
}


// How the matvec reads its input (each needs a prep pass into the scratch buffer, except f32):
//   f32   the f32 activations as they are
//   f16   packed to f16 first (pack_f16.wgsl): half the input reads; core WGSL
//   half  f16 input, and the weights dequantized and multiplied in f16 (needs shader-f16)
//   dp4a  quantized to q8_1 first (quantize_q8_1.wgsl), int8 dot products (needs the
//         packed_4x8_integer_dot_product language feature, which may be emulated, e.g. on Metal)
export type Path = 'f32' | 'f16' | 'half' | 'dp4a';
// swiglu: the input is ffn_up's output (gate, then up; stride covers both) and the matmul's input
// is silu(gate) * up, computed by the conversion pass (MatVec.fusesSwiglu: paths that have one).
type Src = { buffer: GPUBuffer; offset: number; stride: number; swiglu?: boolean };

// Kernel choices measured on this device (MatVec.tune): the path, and [lanes, rows, subgroups 0/1]
// per weight shape, path and kernel width where they beat the built-in rule.
// sg: subgroup kernels give the same results here (a row's consecutive lanes share a subgroup).
// gemm: from this many columns the tiled GEMM (matmul.ts) is faster (0: never); gemmTn, gemm16:
// its variant (columns per tile, f16 math); gemmLog: what Gemm.tune measured.
export type Tuning = { path: Path; pick: Record<string, [number, number, number]>; sg?: boolean; gemm?: number; gemmTn?: 32 | 64; gemm16?: boolean; gemmLog?: Record<string, unknown> };
type Cfg = { lanes: number; rows: number; sg: boolean };

// IEEE half bits of v (round to nearest even; tiny values flush to 0, which is fine for test data).
export function f16bits(v: number) {
  const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0];
  const sign = (u >>> 16) & 0x8000, e = ((u >>> 23) & 0xff) - 112, m = u & 0x7fffff;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7c00;
  let h = (e << 10) | (m >>> 13);
  const rest = m & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && h & 1)) h++;
  return sign | h;
}

// Pipelines are shared by every MatVec on a device (the tuner compiles them, the engine reuses them).
type Pipe = { pipe: GPUComputePipeline; groups: BindGroups };
const pipeCache = new WeakMap<GPUDevice, Map<string, Pipe>>();

export class MatVec {
  private pipes: Map<string, Pipe>;
  private prep: Pipe | null;
  private prepSwiglu: Pipe | null = null;
  readonly uniforms: Uniforms;
  private slot = 0;

  // sgMin: the device's smallest subgroup size, 0 without the subgroups feature (the SUBGROUPS
  // variant needs LANES <= it). direct: on the f16 paths, the input already is f16 (the kernels
  // producing it write f16, see Engine), so there is no pack pass.
  constructor(private device: GPUDevice, readonly path: Path, uniformSlots = 512, private tuning: Tuning | null = null, readonly sgMin = 0, readonly direct = false) {
    if (direct && path !== 'f16' && path !== 'half') throw new Error(`matvec: direct input is f16 only (path ${path})`);
    let pipes = pipeCache.get(device);
    if (!pipes) pipeCache.set(device, (pipes = new Map()));
    this.pipes = pipes;
    this.uniforms = new Uniforms(device, uniformSlots, 'matvec params');
    this.prep = this.prepPipe(false);
  }

  // Whether matmul takes `swiglu` input (the conversion pass computes it).
  get fusesSwiglu() {
    return this.prep !== null;
  }

  private prepPipe(swiglu: boolean): Pipe | null {
    const path = this.path;
    const src = path === 'dp4a' ? quantSrc : path === 'f32' || this.direct ? null : packSrc;
    if (!src) return null;
    const key = `prep/${path === 'dp4a' ? 'q8' : 'f16'}${swiglu ? '/swiglu' : ''}`;
    let p = this.pipes.get(key);
    if (!p) {
      const pipe = pipeline(this.device, preprocess(src, swiglu ? { SWIGLU: true } : {}), key);
      this.pipes.set(key, (p = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) }));
    }
    return p;
  }

  // Call once per step before encoding: uniform slots are handed out in encode order.
  reset() {
    this.slot = 0;
  }

  // Bytes of scratch the path needs for `cols` columns of `k` values.
  static scratchBytes(path: Path, k: number, cols: number) {
    return path === 'dp4a' ? (k / 32) * cols * 36 : path === 'f32' ? 0 : k * cols * 2;
  }

  // out[c][row] (f32, at out offset floats + c * w.n) = W · input column c, for c < cols. The
  // input is [cols][k] at (buffer, offset, stride), in f32 values (or f16 ones when direct); paths
  // other than f32 first convert all of it into `scratch` (MatVec.scratchBytes(path, k, cols)
  // bytes) in one pass. cfg: force one shape (the tuner), else the tuned / built-in one per width.
  matmul(pass: GPUComputePassEncoder, w: Weight, input: Src, cols: number, out: { buffer: GPUBuffer; offset: number }, scratch: GPUBuffer | null, cfg?: Cfg) {
    const path = this.path, k = w.k;
    if (input.swiglu && !this.prep) throw new Error(`matvec path ${path}: no conversion pass to compute SwiGLU in`);
    const prep = input.swiglu ? (this.prepSwiglu ??= this.prepPipe(true)) : this.prep;
    if (prep) {
      if (!scratch) throw new Error(`matvec path ${path} needs a scratch buffer`);
      const s = this.slot++;
      this.uniforms.set(s, [input.offset, input.stride, k, cols]);
      pass.setPipeline(prep.pipe);
      pass.setBindGroup(0, prep.groups.get([{ buffer: input.buffer }, { buffer: scratch, offset: 0, size: MatVec.scratchBytes(path, k, cols) }, this.uniforms.binding(s, 16)]));
      const [x, y] = grid(this.device, Math.ceil(((path === 'dp4a' ? k / 32 : k / 4) * cols) / 64));
      pass.dispatchWorkgroups(x, y);
    }
    // groups of 8 columns in one dispatch per weight chunk, the 1..7 left over in one more
    const full = Math.floor(cols / 8), rest = cols % 8;
    if (full) this.dispatch(pass, w, input, 0, 8, full, cols, out, scratch, cfg);
    if (rest) this.dispatch(pass, w, input, full * 8, rest, 1, cols, out, scratch, cfg);
  }

  // `count` groups of n columns from column c0 (the kernel adds 8 columns per group).
  private dispatch(pass: GPUComputePassEncoder, w: Weight, input: Src, c0: number, n: number, count: number, cols: number, out: { buffer: GPUBuffer; offset: number }, scratch: GPUBuffer | null, cfg?: Cfg) {
    const path = this.path, k = w.k;
    const width = MatVec.width(n);
    const c = cfg ?? this.config(w, width, n);
    const { pipe, groups } = this.get(w.type, width, c);
    pass.setPipeline(pipe);
    const asIs = path === 'f32' || this.direct; // the kernel reads `input` itself
    // where column c0 starts: in input values, or in the scratch (q8_1 words / halves)
    const off = asIs ? input.offset + c0 * input.stride : path === 'dp4a' ? c0 * (k / 32) * 9 : c0 * k;
    for (const ch of w.chunks) {
      const s = this.slot++;
      // offset_src0 (blocks), offset_src1, offset_dst (floats), m (rows of this chunk), n (columns
      // per group), k, stride_01 (blocks), stride_11, -, -, -, dst column stride (floats; the full
      // N, so chunks land side by side), ...
      this.uniforms.set(s, [0, off, out.offset + c0 * w.n + ch.row0, ch.rows, n, k, k / 256, asIs ? input.stride : k, 0, 0, 0, w.n, 1, 1, 1, 1]);
      const src1: GPUBufferBinding = asIs ? { buffer: input.buffer } : { buffer: scratch!, offset: 0, size: MatVec.scratchBytes(path, k, cols) };
      pass.setBindGroup(0, groups.get([{ buffer: w.buffer, offset: ch.offset, size: ch.size }, src1, { buffer: out.buffer }, this.uniforms.binding(s, 64)]));
      const [x, y] = grid(this.device, Math.ceil(ch.rows / ((64 / c.lanes) * c.rows)));
      pass.dispatchWorkgroups(x, y, count);
    }
  }

  private static width(cols: number) {
    return cols === 1 ? 1 : cols <= 4 ? 4 : 8;
  }
  private static key(w: Weight, path: Path, width: number) {
    return `${w.type}/${w.k}x${w.n}/${path}/${width}`;
  }

  private config(w: Weight, width: number, cols: number): Cfg {
    const t = this.tuning?.path === this.path ? this.tuning.pick[MatVec.key(w, this.path, width)] : undefined;
    if (t && (!t[2] || t[0] <= this.sgMin)) return { lanes: t[0], rows: t[1], sg: !!t[2] };
    // tuned on an RTX 5090 (engine/test/matvec): see llama.cpp-webgpu-matvec-k.patch for the same rule
    if (this.path === 'dp4a') return { lanes: 16, rows: cols <= 2 ? 1 : 2, sg: false };
    const lanes = cols === 1 ? (w.n >= 8192 && w.n < 65536 ? 4 : 16) : w.n >= 8192 ? 8 : 16;
    const rows = cols === 1 ? (w.n >= 8192 && w.n < 65536 ? 1 : 2) : 4;
    return { lanes, rows, sg: false };
  }

  // Times the kernel on this device over the model's matrices (`weights`, in the order a forward
  // pass runs them, so each timing streams them from memory as the engine does rather than
  // re-reading one that sits in cache). First the path, each with the built-in shapes over all of
  // them: paths[0] (the default) stays unless another is clearly (10%) faster and gives the same
  // results as f32 within its rounding. Then (lanes, rows, subgroups) per shape and width on that
  // path, over the matrices of that shape: another choice replaces the built-in one only when it is
  // clearly faster and still is when timed again, so timing noise can't make things worse. The
  // built-in rule was tuned on an RTX 5090; other GPUs (Apple's especially) can prefer other shapes
  // and paths. direct: the f16 paths will read f16 input as is (no pack pass), so they are timed so.
  static async tune(device: GPUDevice, weights: Weight[], paths: Path[], sgMin = 0, direct = false): Promise<Tuning> {
    const WIDTHS = [1, 4, 8];
    const share: Record<number, number> = { 1: 1, 4: 1, 8: 4 }; // the engine mostly runs groups of 8
    const shapes = new Map<string, Weight[]>();
    for (const w of weights) {
      const k = `${w.type}/${w.k}x${w.n}`;
      shapes.set(k, [...(shapes.get(k) ?? []), w]);
    }
    const maxK = Math.max(...weights.map((w) => w.k));
    const maxN = Math.max(...weights.map((w) => w.n));
    const x = device.createBuffer({ size: maxK * 8 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    // smooth values (q8_1 rounds a block with an outlier coarsely, which is not what this checks)
    const xs = new Float32Array(maxK * 8).map((_, i) => Math.sin(i * 0.7) * 0.5);
    device.queue.writeBuffer(x, 0, xs);
    // the same values as f16, for direct input
    const xh = device.createBuffer({ size: maxK * 8 * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(xh, 0, new Uint16Array(xs.length).map((_, i) => f16bits(xs[i])));
    const isDirect = (p: Path) => direct && (p === 'f16' || p === 'half');
    const out = device.createBuffer({ size: maxN * 8 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const scratch = device.createBuffer({ size: Math.max(16, ...paths.map((p) => MatVec.scratchBytes(p, maxK, 8))), usage: GPUBufferUsage.STORAGE });
    const pick: Tuning['pick'] = {};
    const SLOTS = 4096;
    const mvs = new Map([...new Set<Path>(['f32', ...paths])].map((p) => [p, new MatVec(device, p, SLOTS, null, sgMin, isDirect(p))]));
    // `ws` once each, `rep` times over, with cfg(w) per matrix
    const encode = (p: Path, ws: Weight[], width: number, cfg: (w: Weight) => Cfg, rep: number) => {
      const mv = mvs.get(p)!;
      mv.reset();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let r = 0; r < rep; r++)
        for (const w of ws) mv.matmul(pass, w, { buffer: isDirect(p) ? xh : x, offset: 0, stride: w.k }, width, { buffer: out, offset: 0 }, scratch, cfg(w));
      pass.end();
      Uniforms.flushAll();
      return enc;
    };
    // Wall-clock timing (the engine's device has no timestamp queries): the matrices are run over
    // again in one submit until that takes >= 5 ms, so submit and wake-up overhead stay small next
    // to it, and the best of 3 counts.
    const reps = new Map<string, number>();
    const time = async (p: Path, ws: Weight[], width: number, cfg: (w: Weight) => Cfg) => {
      const run = async (rep: number) => {
        const enc = encode(p, ws, width, cfg, rep);
        const t = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - t) / rep;
      };
      const id = `${p}/${width}/${ws.map((w) => w.buffer.label).join()}`;
      let rep = reps.get(id);
      if (!rep) {
        const max = Math.max(1, Math.floor(SLOTS / ws.reduce((a, w) => a + 1 + w.chunks.length, 0))); // uniform slots
        await run(1); // warm-up
        for (rep = 1; rep < max && (await run(rep)) * rep < 5; ) rep = Math.min(max, rep * 2);
        reps.set(id, rep);
      }
      return Math.min(await run(rep), await run(rep), await run(rep));
    };
    const result = async (p: Path, w: Weight, width: number, cfg: Cfg) => {
      const enc = encode(p, [w], width, () => cfg, 1);
      const rb = device.createBuffer({ size: width * w.n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(out, 0, rb, 0, rb.size);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const y = new Float32Array(rb.getMappedRange().slice(0));
      rb.destroy();
      return y;
    };
    // largest difference relative to the rms of the reference
    const err = (a: Float32Array, ref: Float32Array) => {
      let d = 0, s = 0;
      for (let i = 0; i < ref.length; i++) (d = Math.max(d, Math.abs(a[i] - ref[i]))), (s += ref[i] * ref[i]);
      return Number.isFinite(d) ? d / Math.sqrt(s / ref.length) : Infinity;
    };
    const dflt = (p: Path, w: Weight, width: number) => mvs.get(p)!.config(w, width, width);
    const probe = weights[0]; // a check of each path's results on one matrix
    let path = paths[0];
    let sg = false;
    try {
      if (paths.length > 1) {
        const ref = await result('f32', probe, 8, dflt('f32', probe, 8));
        const total = new Map<Path, number>();
        for (const p of paths) {
          if (err(await result(p, probe, 8, dflt(p, probe, 8)), ref) > 0.05) continue; // broken here
          let sum = 0;
          for (const width of WIDTHS) sum += share[width] * (await time(p, weights, width, (w) => dflt(p, w, width)));
          total.set(p, sum);
        }
        const best = [...total].sort((a, b) => a[1] - b[1])[0];
        if (best && (!total.has(paths[0]) || best[1] < total.get(paths[0])! * 0.9)) path = best[0];
      }
      const mv = mvs.get(path)!;
      // subgroups only where they give the same results (a row's lanes must share a subgroup)
      sg = sgMin >= 4;
      if (sg) {
        const d = dflt(path, probe, 8);
        sg = err(await result(path, probe, 8, { lanes: 4, rows: d.rows, sg: true }), await result(path, probe, 8, { lanes: 4, rows: d.rows, sg: false })) < 1e-5;
      }
      const cands = [4, 8, 16].flatMap((lanes) =>
        (path === 'dp4a' ? [1, 2] : [1, 2, 4]).flatMap((rows) => (sg && lanes <= sgMin ? [false, true] : [false]).map((s) => ({ lanes, rows, sg: s }))),
      );
      await Promise.all([...shapes.values()].flatMap(([w]) => WIDTHS.flatMap((width) => cands.map((c) => mv.compile(w.type, width, c)))));
      for (const ws of shapes.values()) {
        const w = ws[0];
        for (const width of WIDTHS) {
          const d = dflt(path, w, width);
          const t = (cfg: Cfg) => time(path, ws, width, () => cfg);
          const base = await t(d);
          let best = base, bestCfg = d;
          for (const cfg of cands) {
            if (cfg.lanes === d.lanes && cfg.rows === d.rows && cfg.sg === d.sg) continue;
            const tc = await t(cfg);
            if (tc < best) (best = tc), (bestCfg = cfg);
          }
          if (bestCfg !== d && best < base * 0.9 && (await t(bestCfg)) < (await t(d)) * 0.9)
            pick[MatVec.key(w, path, width)] = [bestCfg.lanes, bestCfg.rows, bestCfg.sg ? 1 : 0];
        }
      }
    } finally {
      x.destroy(), xh.destroy(), out.destroy(), scratch.destroy();
      for (const mv of mvs.values()) mv.uniforms.buffer.destroy();
    }
    return { path, pick, sg };
  }

  private static pipeKey(type: QType, path: Path, width: number, c: Cfg) {
    return `${type}/${path}/${width}/${c.lanes}/${c.rows}${c.sg ? '/sg' : ''}`;
  }

  private compile(type: QType, width: number, c: Cfg) {
    const key = MatVec.pipeKey(type, this.path, width, c);
    if (this.pipes.has(key)) return;
    const code = this.source(type, width, c);
    const label = `mul_mat_vec_k ${key}`;
    return this.device
      .createComputePipelineAsync({ label, layout: 'auto', compute: { module: this.device.createShaderModule({ label, code }), entryPoint: 'main' } })
      .then((pipe) => void this.pipes.set(key, { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) }));
  }

  private source(type: QType, width: number, c: Cfg) {
    const defs: Record<string, string | true> = { [type]: true, LANES: `${c.lanes}u` };
    if (this.path === 'dp4a') defs.DP4A = true;
    if (this.path === 'f16' || this.path === 'half') defs.F16 = true;
    if (this.path === 'half') defs.HALF = true;
    if (c.sg) defs.SUBGROUPS = true;
    if (width >= 4) defs.MULTI = true;
    if (width >= 8) defs.COLS8 = true;
    if (c.rows >= 2) defs.ROWS2 = true;
    if (c.rows >= 4) defs.ROWS4 = true;
    return preprocess(matvecSrc, defs);
  }

  private get(type: QType, width: number, c: Cfg) {
    const key = MatVec.pipeKey(type, this.path, width, c);
    let p = this.pipes.get(key);
    if (!p) {
      const pipe = pipeline(this.device, this.source(type, width, c), `mul_mat_vec_k ${key}`);
      p = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) };
      this.pipes.set(key, p);
    }
    return p;
  }
}
