// In-place NEOX RoPE with ggml's YaRN (wgsl/rope_neox.wgsl; engine/SPEC.md "RoPE").
// Rotates `heads` heads of 128 per token; for PLaMo q and k are adjacent in the qkv buffer
// (q heads at 0..2047, k at 2048..2175), so one call with heads 17, headStride 128,
// tokenStride 2304 does both. Positions: one u32 per token (any order, any value < 2^16 exact).
import src from '../wgsl/rope_neox.wgsl' with { type: 'text' };
import { Kernel } from './rms_norm';

export type RopeParams = {
  base: number;
  freqScale: number;
  extFactor: number;
  attnFactor: number;
  nCtxOrig?: number; // 4096
  betaFast?: number; // 32
  betaSlow?: number; // 1
};

// PLaMo 3 layers (SPEC.md): full attention (layers 7, 15) and sliding window (the rest).
export const ROPE_FULL: RopeParams = { base: 1e6, freqScale: 1 / 256, extFactor: 1, attnFactor: 1 };
export const ROPE_WINDOW: RopeParams = { base: 1e4, freqScale: 1, extFactor: 1, attnFactor: 1 };

const N_DIMS = 128;
const TABLE = 4 * (N_DIMS / 2); // floats per parameter set

// v rounded to 8 significant bits
const round8 = (v: number) => {
  if (v === 0) return 0;
  const e = Math.floor(Math.log2(Math.abs(v))) - 7;
  return Math.round(v / 2 ** e) * 2 ** e;
};

// Per pair i (0..63): frequency in turns per position as [hi, mid, lo, 0] (hi, mid: 8 significant
// bits each), and mscale.
export function ropeTable(p: RopeParams) {
  const nCtx = p.nCtxOrig ?? 4096, bf = p.betaFast ?? 32, bs = p.betaSlow ?? 1;
  const corrDim = (r: number) => (N_DIMS * Math.log(nCtx / (r * 2 * Math.PI))) / (2 * Math.log(p.base));
  const lo = Math.max(0, Math.floor(corrDim(bf)));
  const hi = Math.min(N_DIMS - 1, Math.ceil(corrDim(bs)));
  const table = new Float32Array(4 * (N_DIMS / 2)); // [hi, mid, lo, 0] per pair
  for (let i = 0; i < N_DIMS / 2; i++) {
    const extrap = Math.pow(p.base, (-2 * i) / N_DIMS);
    let mix = 0;
    if (p.extFactor !== 0) mix = (1 - Math.min(1, Math.max(0, (i - lo) / Math.max(0.001, hi - lo)))) * p.extFactor;
    const f = (extrap * (p.freqScale * (1 - mix) + mix)) / (2 * Math.PI);
    const fh = round8(f), fm = round8(f - fh);
    table.set([fh, fm, f - fh - fm, 0], 4 * i);
  }
  const mscale = p.attnFactor * (p.extFactor !== 0 ? 1 + 0.1 * Math.log(1 / p.freqScale) : 1);
  return { table, mscale };
}

export class RopeNeox {
  private k: Kernel;
  private tables: GPUBuffer;
  private sets = new Map<string, { index: number; mscale: number }>();
  private static MAX_SETS = 16;

  constructor(
    private device: GPUDevice,
    slots = 256,
  ) {
    this.k = new Kernel(device, src, 'rope_neox', slots);
    this.tables = device.createBuffer({ label: 'rope tables', size: RopeNeox.MAX_SETS * TABLE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  private set(p: RopeParams) {
    const key = JSON.stringify([p.base, p.freqScale, p.extFactor, p.attnFactor, p.nCtxOrig ?? 4096, p.betaFast ?? 32, p.betaSlow ?? 1]);
    let s = this.sets.get(key);
    if (!s) {
      if (this.sets.size >= RopeNeox.MAX_SETS) throw new Error('rope_neox: too many parameter sets');
      const { table, mscale } = ropeTable(p);
      s = { index: this.sets.size, mscale };
      this.device.queue.writeBuffer(this.tables, s.index * TABLE * 4, table);
      this.sets.set(key, s);
    }
    return s;
  }

  encode(
    pass: GPUComputePassEncoder,
    a: {
      x: { buffer: GPUBuffer; offset?: number; tokenStride: number; headStride?: number };
      heads: number;
      n: number;
      pos: { buffer: GPUBuffer; offset?: number }; // u32 per token
      params: RopeParams;
    },
  ) {
    const rows = a.n * a.heads;
    if (rows === 0) return;
    const set = this.set(a.params);
    const hs = a.x.headStride ?? N_DIMS;
    const b = this.k.bind({
      BUF_X: { buffer: a.x.buffer, offset: a.x.offset ?? 0, size: (a.n - 1) * a.x.tokenStride + (a.heads - 1) * hs + N_DIMS },
      BUF_POS: { buffer: a.pos.buffer, offset: a.pos.offset ?? 0, size: a.n },
      BUF_F: { buffer: this.tables, offset: set.index * TABLE, size: TABLE },
    });
    const s = this.k.params([rows, a.heads, b.base.BUF_X, a.x.tokenStride, hs, b.base.BUF_POS, b.base.BUF_F, set.mscale], ['u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'f32']);
    this.k.run(pass, b, s, rows);
  }
}
