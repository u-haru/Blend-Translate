// Matrix (Q4_K / Q6_K, ggml block layout) × 1..8 activation columns: wgsl/mul_mat_vec_k.wgsl.
// With dp4a the activations are first quantized to q8_1 (wgsl/quantize_q8_1.wgsl) once per input
// and shared by every matrix that reads that input.
import matvecSrc from '../wgsl/mul_mat_vec_k.wgsl' with { type: 'text' };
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

// Input formats the matvec reads: f32 activations, or their q8_1 copy (dp4a).
export type MatInput = { buffer: GPUBuffer; offset: number; stride: number } | { q8: GPUBuffer; offset: number };

export class MatVec {
  private pipes = new Map<string, { pipe: GPUComputePipeline; groups: BindGroups }>();
  private quant: GPUComputePipeline | null;
  private quantGroups: BindGroups | null;
  readonly uniforms: Uniforms;
  private slot = 0;

  constructor(private device: GPUDevice, readonly dp4a: boolean, uniformSlots = 512) {
    this.uniforms = new Uniforms(device, uniformSlots, 'matvec params');
    this.quant = dp4a ? pipeline(device, quantSrc, 'quantize_q8_1') : null;
    this.quantGroups = this.quant ? new BindGroups(device, this.quant.getBindGroupLayout(0)) : null;
  }

  // Call once per step before encoding: uniform slots are handed out in encode order.
  reset() {
    this.slot = 0;
  }

  // Bytes needed for the q8_1 copy of `cols` columns of `k` values.
  static q8Bytes(k: number, cols: number) {
    return (k / 32) * cols * 36;
  }

  // f32 [cols][k] at (buffer, offset floats, stride floats) -> q8_1 blocks in q8 (from byte 0 of q8Offset)
  encodeQuantize(pass: GPUComputePassEncoder, src: { buffer: GPUBuffer; offset: number; stride: number }, k: number, cols: number, q8: GPUBuffer, q8Offset = 0) {
    if (!this.quant || !this.quantGroups) throw new Error('quantize needs dp4a');
    const s = this.slot++;
    this.uniforms.set(s, [src.offset, src.stride, k, cols]);
    pass.setPipeline(this.quant);
    pass.setBindGroup(
      0,
      this.quantGroups.get([
        { buffer: src.buffer },
        { buffer: q8, offset: q8Offset, size: MatVec.q8Bytes(k, 8) },
        this.uniforms.binding(s, 16),
      ]),
    );
    const [x, y] = grid(this.device, Math.ceil(((k / 32) * cols) / 64));
    pass.dispatchWorkgroups(x, y);
  }

  // out[c][row] (f32, at out offset floats + c * w.n) = W · input column c, for c < cols (1..8)
  encode(pass: GPUComputePassEncoder, w: Weight, input: MatInput, cols: number, out: { buffer: GPUBuffer; offset: number }) {
    const dp4a = 'q8' in input;
    const width = cols === 1 ? 1 : cols <= 4 ? 4 : 8;
    // tuned on an RTX 5090 (engine/test/matvec): see llama.cpp-webgpu-matvec-k.patch for the same rule
    const lanes = dp4a ? 16 : cols === 1 ? (w.n >= 8192 && w.n < 65536 ? 4 : 16) : w.n >= 8192 ? 8 : 16;
    const rows = dp4a ? (cols <= 2 ? 1 : 2) : cols === 1 ? (w.n >= 8192 && w.n < 65536 ? 1 : 2) : 4;
    const { pipe, groups } = this.get(w.type, dp4a, width, lanes, rows);
    pass.setPipeline(pipe);
    for (const ch of w.chunks) {
      const s = this.slot++;
      // offset_src0 (blocks), offset_src1 (floats), offset_dst (floats), m (rows of this chunk), n, k,
      // stride_01 (blocks), stride_11, -, -, -, dst column stride (floats; the full N, so chunks
      // land side by side), ...
      this.uniforms.set(s, [0, dp4a ? 0 : input.offset, out.offset + ch.row0, ch.rows, cols, w.k, w.k / 256, dp4a ? 0 : input.stride, 0, 0, 0, w.n, 1, 1, 1, 1]);
      const src1: GPUBufferBinding = dp4a ? { buffer: input.q8, offset: input.offset, size: MatVec.q8Bytes(w.k, cols) } : { buffer: input.buffer };
      pass.setBindGroup(0, groups.get([{ buffer: w.buffer, offset: ch.offset, size: ch.size }, src1, { buffer: out.buffer }, this.uniforms.binding(s, 64)]));
      const [x, y] = grid(this.device, Math.ceil(ch.rows / ((64 / lanes) * rows)));
      pass.dispatchWorkgroups(x, y);
    }
  }

  private get(type: QType, dp4a: boolean, width: number, lanes: number, rows: number) {
    const key = `${type}/${dp4a}/${width}/${lanes}/${rows}`;
    let p = this.pipes.get(key);
    if (!p) {
      const defs: Record<string, string | true> = { [type]: true, LANES: `${lanes}u` };
      if (dp4a) defs.DP4A = true;
      if (width >= 4) defs.MULTI = true;
      if (width >= 8) defs.COLS8 = true;
      if (rows >= 2) defs.ROWS2 = true;
      if (rows >= 4) defs.ROWS4 = true;
      const pipe = pipeline(this.device, preprocess(matvecSrc, defs), `mul_mat_vec_k ${key}`);
      p = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)) };
      this.pipes.set(key, p);
    }
    return p;
  }
}
