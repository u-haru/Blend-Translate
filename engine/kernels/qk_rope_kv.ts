// q/k RMS norm + RoPE + KV-cache write in one pass (wgsl/qk_rope_kv.wgsl), for PLaMo's qkv rows
// (16 q heads, then k, then v, 128 each). Replaces RmsNorm (q_norm, k_norm) + RopeNeox + KvWrite
// in the engine's layer loop: three dispatches fewer per layer.
import src from '../wgsl/qk_rope_kv.wgsl' with { type: 'text' };
import type { CacheLayout } from './attention';
import { BindGroups, grid, pipeline, Uniforms } from './common';
import { ropeTable, type RopeParams } from './rope_neox';

export class QkRopeKv {
  private pipe: GPUComputePipeline;
  private groups: BindGroups;
  readonly uniforms: Uniforms;
  private slot = 0;
  private tables = new Map<RopeParams, { buffer: GPUBuffer; mscale: number }>();

  constructor(private device: GPUDevice, uniformSlots = 64) {
    this.pipe = pipeline(device, src, 'qk_rope_kv');
    this.groups = new BindGroups(device, this.pipe.getBindGroupLayout(0));
    this.uniforms = new Uniforms(device, uniformSlots, 'qk_rope_kv params');
  }

  // Call once per step before encoding: uniform slots are handed out in encode order.
  reset() {
    this.slot = 0;
  }

  private table(p: RopeParams) {
    let t = this.tables.get(p);
    if (!t) {
      const { table, mscale } = ropeTable(p);
      const buffer = this.device.createBuffer({ label: 'rope table', size: table.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buffer, 0, table);
      this.tables.set(p, (t = { buffer, mscale }));
    }
    return t;
  }

  encode(
    pass: GPUComputePassEncoder,
    a: CacheLayout & {
      n: number; // tokens
      qkv: GPUBuffer; // f32 [n][stride]
      stride?: number; // default 2304
      meta: GPUBuffer; // u32 (slot, pos) per token
      metaOffset?: number; // u32 units
      qNorm: GPUBuffer; // f32 [128]
      kNorm: GPUBuffer; // f32 [128]
      eps: number;
      rope: RopeParams;
    },
  ) {
    if (a.n <= 0) return;
    const s = this.slot++;
    const t = this.table(a.rope);
    this.uniforms.set(s, [a.n, a.stride ?? 2304, a.ring, a.rows, a.metaOffset ?? 0, a.eps, t.mscale, 0], ['u32', 'u32', 'u32', 'u32', 'u32', 'f32', 'f32', 'u32']);
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.groups.get([{ buffer: a.qkv }, { buffer: a.meta }, { buffer: a.qNorm }, { buffer: a.kNorm }, { buffer: t.buffer }, { buffer: a.kCache }, { buffer: a.vCache }, this.uniforms.binding(s, 32)]));
    const [x, y] = grid(this.device, a.n * 18);
    pass.dispatchWorkgroups(x, y);
  }
}
