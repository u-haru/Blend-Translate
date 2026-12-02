// Matrix (Q4_K / Q6_K) × many activation columns: wgsl/mul_mat_k.wgsl, a tiled GEMM for prompt
// tokens. The matvec (matvec.ts) handles 1..8 columns per call and dequantizes the weights again for
// every group of 8; this kernel dequantizes each 64 × 32 tile of weights once for 32 columns. Where
// it wins depends on the GPU (Gemm.tune measures it): on compute-bound GPUs (Apple's) the
// dequantization is most of the matvec's work.
import gemmSrc from '../wgsl/mul_mat_k.wgsl' with { type: 'text' };
import { BindGroups, pipeline, preprocess, Uniforms } from './common';
import { f16bits, MatVec, type Path, type QType, type Tuning, type Weight } from './matvec';

type Pipe = { pipe: GPUComputePipeline; groups: BindGroups };
const pipeCache = new WeakMap<GPUDevice, Map<string, Pipe>>();
const TM = 64, TN = 32;

export class Gemm {
  readonly uniforms: Uniforms;
  private slot = 0;
  private pipes: Map<string, Pipe>;

  // half: the input is f16 (the engine's f16 activations), else f32.
  constructor(private device: GPUDevice, readonly half: boolean, uniformSlots = 512) {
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
      pass.dispatchWorkgroups(Math.ceil(ch.rows / TM), Math.ceil(cols / TN));
    }
  }

  private get(type: QType) {
    const key = `gemm/${type}/${this.half ? 'f16' : 'f32'}`;
    let p = this.pipes.get(key);
    if (!p) {
      const defs: Record<string, true> = { [type]: true };
      if (this.half) defs.F16 = true;
      const pipe = pipeline(this.device, preprocess(gemmSrc, defs), `mul_mat_k ${key}`);
      this.pipes.set(key, (p = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) }));
    }
    return p;
  }

  // The fewest columns from which the GEMM runs the model's matrices clearly (10%) faster than the
  // tuned matvec in groups of 8, timed at 16, 32 and 64 columns over all of them in forward order
  // (as MatVec.tune does); 0 if it never does. Each count is timed twice so noise can't pick it.
  static async tune(device: GPUDevice, weights: Weight[], path: Path, tuning: Tuning | null, sgMin: number, half: boolean): Promise<number> {
    const COLS = [16, 32, 64];
    const maxK = Math.max(...weights.map((w) => w.k));
    const maxN = Math.max(...weights.map((w) => w.n));
    const C = COLS[COLS.length - 1];
    const xs = new Float32Array(maxK * C).map((_, i) => Math.sin(i * 0.7) * 0.5);
    const x = device.createBuffer({ size: xs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (half) device.queue.writeBuffer(x, 0, new Uint16Array(xs.length).map((_, i) => f16bits(xs[i])));
    else device.queue.writeBuffer(x, 0, xs);
    const out = device.createBuffer({ size: maxN * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const scratchBytes = MatVec.scratchBytes(path, maxK, 8);
    const scratch = scratchBytes ? device.createBuffer({ size: scratchBytes, usage: GPUBufferUsage.STORAGE }) : null;
    const SLOTS = 4096;
    const mv = new MatVec(device, path, SLOTS, tuning, sgMin, half);
    const gemm = new Gemm(device, half, SLOTS);
    const encode = (useGemm: boolean, cols: number, rep: number, ws = weights) => {
      mv.reset(), gemm.reset();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let r = 0; r < rep; r++)
        for (const w of ws) {
          if (useGemm) gemm.matmul(pass, w, { buffer: x, offset: 0, stride: w.k }, cols, { buffer: out, offset: 0 });
          else for (let c0 = 0; c0 < cols; c0 += 8) mv.matmul(pass, w, { buffer: x, offset: c0 * w.k, stride: w.k }, Math.min(8, cols - c0), { buffer: out, offset: c0 * w.n }, scratch);
        }
      pass.end();
      Uniforms.flushAll();
      return enc;
    };
    const run = async (useGemm: boolean, cols: number, rep: number) => {
      const enc = encode(useGemm, cols, rep);
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t) / rep;
    };
    const time = async (useGemm: boolean, cols: number) => {
      const per = weights.reduce((a, w) => a + w.chunks.length * (useGemm ? 1 : 2 * Math.ceil(cols / 8)), 0);
      const max = Math.max(1, Math.floor(SLOTS / per));
      await run(useGemm, cols, 1); // warm-up
      let rep = 1;
      while (rep < max && (await run(useGemm, cols, rep)) * rep < 5) rep = Math.min(max, rep * 2);
      return Math.min(await run(useGemm, cols, rep), await run(useGemm, cols, rep), await run(useGemm, cols, rep));
    };
    const result = async (useGemm: boolean, w: Weight, cols: number) => {
      const enc = encode(useGemm, cols, 1, [w]);
      const rb = device.createBuffer({ size: cols * w.n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(out, 0, rb, 0, rb.size);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const y = new Float32Array(rb.getMappedRange().slice(0));
      rb.destroy();
      return y;
    };
    try {
      // the same results as the matvec (both types) within rounding, or never
      for (const t of ['Q4_K', 'Q6_K'] as QType[]) {
        const w = weights.find((w) => w.type === t);
        if (!w) continue;
        const [a, ref] = [await result(true, w, 40), await result(false, w, 40)];
        let d = 0, s = 0;
        for (let i = 0; i < ref.length; i++) (d = Math.max(d, Math.abs(a[i] - ref[i]))), (s += ref[i] * ref[i]);
        if (!(d / Math.sqrt(s / ref.length) < 0.05)) return 0;
      }
      let min = 0;
      for (const cols of [...COLS].reverse()) {
        const wins = async () => (await time(true, cols)) < (await time(false, cols)) * 0.9;
        if (!((await wins()) && (await wins()))) break;
        min = cols / 2 + 1; // from the first count above the next smaller one tried
      }
      return min;
    } finally {
      x.destroy(), out.destroy(), scratch?.destroy();
      mv.uniforms.buffer.destroy(), gemm.uniforms.buffer.destroy();
    }
  }
}
