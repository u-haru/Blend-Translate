// KV-cache write (wgsl/kv_write.wgsl) and causal MQA attention over the f16 cache
// (wgsl/attention.wgsl + wgsl/attention_combine.wgsl). See the WGSL headers for the math/layout.
//
// Metadata buffer (shared by both): u32 pairs [slot, pos] per token, token t at
// metaOffset + 2t (u32 units). Caches: one K and one V buffer per layer, each
// slots * rows * 64 u32 (row = 128 f16), slot s at s * rows * 64 u32; usage STORAGE.
//   full layer   window 0,    ring = rows = ctx
//   window layer window 2048, ring = rows >= 2048 — and >= 2047 + the largest prefill chunk when
//                kv_write of a chunk runs before its attention (e.g. 2560 for chunks <= 512)
import attnSrc from '../wgsl/attention.wgsl' with { type: 'text' };
import combineSrc from '../wgsl/attention_combine.wgsl' with { type: 'text' };
import kvSrc from '../wgsl/kv_write.wgsl' with { type: 'text' };
import { BindGroups, grid, pipeline, preprocess, Uniforms } from './common';

export const HEADS = 16;
export const HEAD_DIM = 128;

export interface CacheLayout {
  kCache: GPUBuffer;
  vCache: GPUBuffer;
  ring: number; // row of position p = slot * rows + p % ring
  rows: number; // rows per slot
}

export interface KvWriteArgs extends CacheLayout {
  n: number; // tokens
  src: GPUBuffer; // f32 activations holding k and v
  stride?: number; // floats per token row (default 2304)
  kOff?: number; // float offset of k in a row (default 2048)
  vOff?: number; // float offset of v in a row (default 2176)
  meta: GPUBuffer;
  metaOffset?: number; // u32 units
}

export class KvWrite {
  private pipe: GPUComputePipeline;
  private groups: BindGroups;
  readonly uniforms: Uniforms;
  private slot = 0;

  constructor(private device: GPUDevice, uniformSlots = 64) {
    this.pipe = pipeline(device, kvSrc, 'kv_write');
    this.groups = new BindGroups(device, this.pipe.getBindGroupLayout(0));
    this.uniforms = new Uniforms(device, uniformSlots, 'kv_write params');
  }

  // Call once per step before encoding: uniform slots are handed out in encode order.
  reset() {
    this.slot = 0;
  }

  encode(pass: GPUComputePassEncoder, a: KvWriteArgs) {
    if (a.n <= 0) return;
    const s = this.slot++;
    if (s >= this.uniforms.slots) throw new Error('kv_write: out of uniform slots (call reset() per step)');
    this.uniforms.set(s, [a.n, a.stride ?? 2304, a.kOff ?? 2048, a.vOff ?? 2176, a.ring, a.rows, a.metaOffset ?? 0, 0]);
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.groups.get([{ buffer: a.src }, { buffer: a.meta }, { buffer: a.kCache }, { buffer: a.vCache }, this.uniforms.binding(s, 32)]));
    const [x, y] = grid(this.device, a.n * HEADS);
    pass.dispatchWorkgroups(x, y);
  }
}

export interface AttentionArgs extends CacheLayout {
  n: number; // query tokens
  window: number; // 0 = full attention, else 2048
  qkv: GPUBuffer; // f32 [n][qkvStride], q (16 x 128) at qOff
  qkvStride?: number; // default 2304 (multiple of 4)
  qOff?: number; // default 0 (multiple of 4)
  meta: GPUBuffer;
  metaOffset?: number; // u32 units
  out: GPUBuffer; // f32 (f16 with options.outF16), token t head h dim d at t * outStride + outOff + h * 128 + d; not the qkv buffer
  outStride?: number; // default 2048 (in halves with outF16)
  outOff?: number; // default 0 (likewise; even)
  // Largest number of visible keys of any token (min(pos + 1, window || pos + 1)); picks the split
  // count. Default: window || rows. Or give `splits` directly.
  maxKeys?: number;
  splits?: number;
}

export interface AttentionOptions {
  uniformSlots?: number; // encodes per step (default 64)
  partialCapacity?: number; // token x split partials kept (default 1024; 8 KiB each)
  minKeysPerSplit?: number; // default 64 (one tile per workgroup: a tile is latency bound)
  targetWorkgroups?: number; // default 1024
  maxSplits?: number; // default 64
  half?: boolean; // q.k in f16 (needs shader-f16)
  subgroups?: boolean; // tile max by subgroup shuffles (needs subgroups of >= 16)
  outF16?: boolean; // write `out` as f16
}

export class Attention {
  private main: GPUComputePipeline;
  private combine: GPUComputePipeline;
  private mainGroups: BindGroups;
  private combineGroups: BindGroups;
  readonly uniforms: Uniforms;
  readonly part: GPUBuffer;
  readonly partMl: GPUBuffer;
  private slot = 0;
  private opts: Required<AttentionOptions>;

  constructor(private device: GPUDevice, options: AttentionOptions = {}) {
    this.opts = { uniformSlots: 64, partialCapacity: 1024, minKeysPerSplit: 64, targetWorkgroups: 1024, maxSplits: 64, half: false, subgroups: false, outF16: false, ...options };
    this.opts.maxSplits = Math.min(this.opts.maxSplits, 256); // combine kernel limit
    const defs: Record<string, true> = {};
    if (this.opts.half) defs.HALF = true;
    if (this.opts.subgroups) defs.SUBGROUPS = true;
    if (this.opts.outF16) defs.OUT_F16 = true;
    this.main = pipeline(device, preprocess(attnSrc, defs), 'attention');
    this.combine = pipeline(device, preprocess(combineSrc, defs), 'attention_combine');
    this.mainGroups = new BindGroups(device, this.main.getBindGroupLayout(0));
    this.combineGroups = new BindGroups(device, this.combine.getBindGroupLayout(0));
    this.uniforms = new Uniforms(device, this.opts.uniformSlots, 'attention params');
    const cap = this.opts.partialCapacity;
    this.part = device.createBuffer({ label: 'attention partials', size: cap * HEADS * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
    this.partMl = device.createBuffer({ label: 'attention partial max/sum', size: cap * HEADS * 8, usage: GPUBufferUsage.STORAGE });
  }

  reset() {
    this.slot = 0;
  }

  // Splits per token: enough workgroups to fill the GPU when n is small, each split >= minKeysPerSplit keys.
  splitsFor(n: number, maxKeys: number) {
    const o = this.opts;
    const s = Math.min(Math.ceil(maxKeys / o.minKeysPerSplit), Math.ceil(o.targetWorkgroups / n), o.maxSplits, Math.floor(o.partialCapacity / n), Math.ceil(maxKeys / 64));
    return Math.max(1, s);
  }

  encode(pass: GPUComputePassEncoder, a: AttentionArgs) {
    if (a.n <= 0) return;
    const splits = a.splits ?? this.splitsFor(a.n, a.maxKeys ?? (a.window || a.rows));
    if (splits > 1 && a.n * splits > this.opts.partialCapacity) throw new Error('attention: n * splits exceeds partialCapacity');
    const s = this.slot++;
    if (s >= this.uniforms.slots) throw new Error('attention: out of uniform slots (call reset() per step)');
    this.uniforms.set(
      s,
      [a.n, splits, a.window, a.ring, a.rows, a.qkvStride ?? 2304, a.qOff ?? 0, a.outStride ?? 2048, a.outOff ?? 0, a.metaOffset ?? 0, 1 / Math.sqrt(HEAD_DIM), 0],
      ['u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'u32', 'f32', 'u32'],
    );
    const u = this.uniforms.binding(s, 48);
    pass.setPipeline(this.main);
    pass.setBindGroup(
      0,
      this.mainGroups.get([{ buffer: a.qkv }, { buffer: a.meta }, { buffer: a.kCache }, { buffer: a.vCache }, { buffer: a.out }, { buffer: this.part }, { buffer: this.partMl }, u]),
    );
    let [x, y] = grid(this.device, a.n * splits);
    pass.dispatchWorkgroups(x, y);
    if (splits > 1) {
      pass.setPipeline(this.combine);
      pass.setBindGroup(0, this.combineGroups.get([{ buffer: a.out }, { buffer: this.part }, { buffer: this.partMl }, u]));
      [x, y] = grid(this.device, a.n * HEADS);
      pass.dispatchWorkgroups(x, y);
    }
  }
}
