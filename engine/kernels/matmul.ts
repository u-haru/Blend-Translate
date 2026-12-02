// Matrix (Q4_K / Q6_K) × many activation columns: wgsl/mul_mat_k.wgsl, a tiled GEMM for prompt
// tokens. The matvec (matvec.ts) dequantizes the weights again for every group of 8 columns; this
// kernel dequantizes each 64-row tile of weights once for 32 or 64 columns. Whether and which
// variant wins depends on the GPU, so Gemm.tune measures them.
import gemmSrc from '../wgsl/mul_mat_k.wgsl' with { type: 'text' };
import { BindGroups, pipeline, preprocess, Uniforms } from './common';
import { f16bits, MatVec, type Path, type QType, type Tuning, type Weight } from './matvec';

type Pipe = { pipe: GPUComputePipeline; groups: BindGroups };
const pipeCache = new WeakMap<GPUDevice, Map<string, Pipe>>();
const TM = 64;

// A kernel variant: columns per tile (64 only with math16: the f32 tiles would not fit in the
// default 16 KiB of workgroup memory), and f16 tiles and products (needs shader-f16).
export type GemmVariant = { tn: 32 | 64; math16: boolean };

export class Gemm {
  readonly uniforms: Uniforms;
  private slot = 0;
  private pipes: Map<string, Pipe>;

  // half: the input is f16 (the engine's f16 activations), else f32.
  constructor(private device: GPUDevice, readonly half: boolean, uniformSlots = 512, readonly variant: GemmVariant = { tn: 32, math16: false }) {
    let pipes = pipeCache.get(device);
    if (!pipes) pipeCache.set(device, (pipes = new Map()));
    this.pipes = pipes;
    this.uniforms = new Uniforms(device, uniformSlots, 'gemm params');
  }

  reset() {
    this.slot = 0;
  }

  // out[c][row] (f32, at out offset floats + c * w.n) = W · input column c, for c < cols. The input
  // is [cols][k] at (buffer, offset, stride), in values (f16 ones when half).
  matmul(pass: GPUComputePassEncoder, w: Weight, input: { buffer: GPUBuffer; offset: number; stride: number }, cols: number, out: { buffer: GPUBuffer; offset: number }) {
    const { pipe, groups } = this.get(w.type);
    pass.setPipeline(pipe);
    for (const ch of w.chunks) {
      const s = this.slot++;
      this.uniforms.set(s, [input.offset, input.stride, out.offset + ch.row0, ch.rows, cols, w.k, w.k / 256, w.n]);
      pass.setBindGroup(0, groups.get([{ buffer: w.buffer, offset: ch.offset, size: ch.size }, { buffer: input.buffer }, { buffer: out.buffer }, this.uniforms.binding(s, 32)]));
      pass.dispatchWorkgroups(Math.ceil(ch.rows / TM), Math.ceil(cols / this.variant.tn));
    }
  }

  private get(type: QType) {
    const v = this.variant;
    const key = `gemm/${type}/${this.half ? 'f16' : 'f32'}/${v.tn}${v.math16 ? '/half' : ''}`;
    let p = this.pipes.get(key);
    if (!p) {
      const defs: Record<string, true> = { [type]: true };
      if (this.half) defs.F16 = true;
      if (v.tn === 64 && !v.math16) throw new Error('mul_mat_k: 64 columns per tile need f16 math');
      if (v.tn === 64) defs.TN64 = true;
      if (v.math16) defs.HALF = true;
      const pipe = pipeline(this.device, preprocess(gemmSrc, defs), `mul_mat_k ${key}`);
      this.pipes.set(key, (p = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) }));
    }
    return p;
  }

  // Which GEMM variant to use and from how many columns. Each variant (32 / 64 columns per tile,
  // f32 / f16 math where the device has shader-f16) must give the matvec's results within
  // rounding; the fastest at 64 columns (twice) is taken, then the fewest columns from which it
  // runs the model's matrices clearly (10%) faster than the tuned matvec, timed at 16, 32 and 64
  // columns over all of them in forward order (as MatVec.tune does), twice each so noise can't
  // pick it. min 0: never. log: each variant's error and timings (ms per pass over the matrices),
  // kept with the tuning so a device's choice can be understood from its saved result.
  static async tune(device: GPUDevice, weights: Weight[], path: Path, tuning: Tuning | null, sgMin: number, half: boolean): Promise<{ min: number; variant: GemmVariant; log: Record<string, unknown> }> {
    const COLS = [16, 32, 64];
    const maxK = Math.max(...weights.map((w) => w.k));
    const maxN = Math.max(...weights.map((w) => w.n));
    const C = COLS[COLS.length - 1];
    const xs = new Float32Array(maxK * C).map((_, i) => Math.sin(i * 0.7) * 0.5);
    const x = device.createBuffer({ size: xs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (half) device.queue.writeBuffer(x, 0, new Uint16Array(xs.length).map((_, i) => f16bits(xs[i])));
    else device.queue.writeBuffer(x, 0, xs);
    const out = device.createBuffer({ size: maxN * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const scratchBytes = MatVec.scratchBytes(path, maxK, C);
    const scratch = scratchBytes ? device.createBuffer({ size: scratchBytes, usage: GPUBufferUsage.STORAGE }) : null;
    const SLOTS = 4096;
    const mv = new MatVec(device, path, SLOTS, tuning, sgMin, half);
    const variants: GemmVariant[] = [{ tn: 32, math16: false }];
    if (device.features.has('shader-f16')) variants.push({ tn: 32, math16: true }, { tn: 64, math16: true });
    const gemms = variants.map((v) => new Gemm(device, half, SLOTS, v));
    const name = (g: Gemm) => `${g.variant.tn}${g.variant.math16 ? 'h' : ''}`;
    // g: a GEMM, or null for the matvec
    const encode = (g: Gemm | null, cols: number, rep: number, ws = weights) => {
      mv.reset();
      for (const k of gemms) k.reset();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let r = 0; r < rep; r++)
        for (const w of ws) {
          if (g) g.matmul(pass, w, { buffer: x, offset: 0, stride: w.k }, cols, { buffer: out, offset: 0 });
          else mv.matmul(pass, w, { buffer: x, offset: 0, stride: w.k }, cols, { buffer: out, offset: 0 }, scratch);
        }
      pass.end();
      Uniforms.flushAll();
      return enc;
    };
    const run = async (g: Gemm | null, cols: number, rep: number) => {
      const enc = encode(g, cols, rep);
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t) / rep;
    };
    const time = async (g: Gemm | null, cols: number) => {
      const per = weights.reduce((a, w) => a + w.chunks.length * (g ? 1 : 3), 0);
      const max = Math.max(1, Math.floor(SLOTS / per));
      await run(g, cols, 1); // warm-up
      let rep = 1;
      while (rep < max && (await run(g, cols, rep)) * rep < 5) rep = Math.min(max, rep * 2);
      return Math.min(await run(g, cols, rep), await run(g, cols, rep), await run(g, cols, rep));
    };
    const result = async (g: Gemm | null, w: Weight, cols: number) => {
      const enc = encode(g, cols, 1, [w]);
      const rb = device.createBuffer({ size: cols * w.n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(out, 0, rb, 0, rb.size);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const y = new Float32Array(rb.getMappedRange().slice(0));
      rb.destroy();
      return y;
    };
    // largest difference from the matvec (both types, 40 columns) relative to its rms
    const refs = new Map<QType, Float32Array>();
    const error = async (g: Gemm) => {
      let worst = 0;
      for (const t of ['Q4_K', 'Q6_K'] as QType[]) {
        const w = weights.find((w) => w.type === t);
        if (!w) continue;
        if (!refs.has(t)) refs.set(t, await result(null, w, 40));
        const [a, ref] = [await result(g, w, 40), refs.get(t)!];
        let d = 0, s = 0;
        for (let i = 0; i < ref.length; i++) (d = Math.max(d, Math.abs(a[i] - ref[i]))), (s += ref[i] * ref[i]);
        const e = d / Math.sqrt(s / ref.length);
        worst = Number.isFinite(e) ? Math.max(worst, e) : Infinity;
      }
      return worst;
    };
    const round = (v: number) => +v.toPrecision(3);
    const log: Record<string, unknown> = { err: {}, ms: {} };
    try {
      const ok: { g: Gemm; t: number }[] = [];
      for (const g of gemms) {
        const e = await error(g);
        (log.err as any)[name(g)] = round(e);
        if (e < 0.05) ok.push({ g, t: await time(g, C) });
      }
      (log.ms as any)[`mv${C}`] = round(await time(null, C));
      for (const o of ok) (log.ms as any)[`${name(o.g)}@${C}`] = round(o.t);
      if (!ok.length) return { min: 0, variant: variants[0], log };
      ok.sort((a, b) => a.t - b.t);
      // the fastest, unless the runner-up is faster when timed again
      let g = ok[0].g;
      if (ok.length > 1 && (await time(ok[1].g, C)) < (await time(g, C))) g = ok[1].g;
      log.pick = name(g);
      let min = 0;
      for (const cols of [...COLS].reverse()) {
        const wins = async () => {
          const [tg, tm] = [await time(g, cols), await time(null, cols)];
          (log.ms as any)[`${name(g)}/mv@${cols}`] = [round(tg), round(tm)];
          return tg < tm * 0.9;
        };
        if (!((await wins()) && (await wins()))) break;
        min = cols / 2 + 1; // from the first count above the next smaller one tried
      }
      return { min, variant: g.variant, log };
    } finally {
      x.destroy(), out.destroy(), scratch?.destroy();
      mv.uniforms.buffer.destroy();
      for (const k of gemms) k.uniforms.buffer.destroy();
    }
  }
}
