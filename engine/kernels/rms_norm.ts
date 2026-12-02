// RMS norm over rows: out[r] = x[r] / sqrt(mean(x[r]²) + eps) * w   (wgsl/rms_norm.wgsl)
//
// Rows are addressed as (token t, head h): x[off + t * tokenStride + h * headStride + i], so the
// same kernel normalizes the hidden state (heads 1, dim 1536) and per-head q/k inside the qkv
// buffer (q: offset 0, heads 16, headStride 128, tokenStride 2304; k: offset 2048, heads 1).
// out defaults to x (in place).
//
// This file also holds the small binding helper (`Kernel`, `Slice`) the other element-wise
// kernels share (rope_neox, swiglu, add_rms_norm, get_rows_q4k, argmax).
import src from '../wgsl/rms_norm.wgsl' with { type: 'text' };
import { BindGroups, grid, pipeline, preprocess, Uniforms } from './common';

// ---- shared helper ------------------------------------------------------------------------------

// A range of a buffer as a kernel touches it, in 4-byte elements, or in f16 elements when `half`
// (the array is then declared array<f16>, which needs shader-f16; only for buffers bound whole).
export type Slice = { buffer: GPUBuffer; offset: number; size: number; half?: boolean };

type Bound = { sig: string; base: Record<string, number>; entries: GPUBufferBinding[]; defs: Record<string, string>; half: Set<number> };

// Element-wise kernels bind every buffer as `array<u32>` (f32 data via bitcast) and name their
// arrays BUF_<X> in WGSL. Logical arrays that live in the same GPUBuffer share one binding (the
// shader is specialized so that e.g. BUF_X and BUF_OUT both become b0): WebGPU/Dawn rejects two
// overlapping writable bindings of one buffer in a dispatch, and in-place operation needs it.
// Buffers up to maxStorageBufferBindingSize are bound whole (so bind groups are cached across
// steps; the element offset goes into the uniforms); larger ones are bound as an aligned window
// covering the slices.
export class Kernel {
  readonly uniforms: Uniforms;
  private slot = 0;
  private variants = new Map<string, { pipe: GPUComputePipeline; groups: BindGroups; used: number[] }>();

  constructor(
    private device: GPUDevice,
    private src: string,
    private label: string,
    readonly slots: number,
  ) {
    this.uniforms = new Uniforms(device, slots, `${label} params`);
  }

  reset() {
    this.slot = 0;
  }

  // Writes the next uniform slot (values are u32 unless kinds says otherwise) and returns it.
  params(values: number[], kinds: ('u32' | 'f32' | 'i32')[] = []) {
    if (this.slot >= this.slots) throw new Error(`${this.label}: out of uniform slots (${this.slots}); call reset() once per step or allocate more`);
    const s = this.slot++;
    this.uniforms.set(s, values, kinds);
    return s;
  }

  bind(arrays: Record<string, Slice>): Bound {
    const L = this.device.limits;
    const bufs: GPUBuffer[] = [];
    const which: Record<string, number> = {};
    for (const [name, a] of Object.entries(arrays)) {
      let k = bufs.indexOf(a.buffer);
      if (k < 0) k = bufs.push(a.buffer) - 1;
      which[name] = k;
    }
    const base: Record<string, number> = {};
    const half = new Set<number>();
    const entries: GPUBufferBinding[] = bufs.map((buffer, k) => {
      const names = Object.keys(which).filter((n) => which[n] === k);
      const h = names.filter((n) => arrays[n].half).length;
      if (h && h < names.length) throw new Error(`${this.label}: ${names.join('+')} share a buffer but not a type`);
      if (h) half.add(k);
      if (h && buffer.size > L.maxStorageBufferBindingSize) throw new Error(`${this.label}: f16 arrays must fit one binding`);
      if (buffer.size <= L.maxStorageBufferBindingSize) {
        for (const n of names) base[n] = arrays[n].offset;
        return { buffer };
      }
      const lo = Math.min(...names.map((n) => arrays[n].offset)) * 4;
      const hi = Math.max(...names.map((n) => arrays[n].offset + arrays[n].size)) * 4;
      const start = Math.floor(lo / L.minStorageBufferOffsetAlignment) * L.minStorageBufferOffsetAlignment;
      const size = Math.min(hi, buffer.size) - start;
      if (size > L.maxStorageBufferBindingSize) throw new Error(`${this.label}: ${names.join('+')} spans ${size} bytes > maxStorageBufferBindingSize`);
      for (const n of names) base[n] = arrays[n].offset - start / 4;
      return { buffer, offset: start, size };
    });
    const defs: Record<string, string> = {};
    for (const [n, k] of Object.entries(which)) defs[n] = `b${k}`;
    return { sig: Object.values(which).join(',') + (half.size ? `|h${[...half].join(',')}` : ''), base, entries, defs, half };
  }

  run(pass: GPUComputePassEncoder, b: Bound, slot: number, workgroups: number, defs: Record<string, string | number | true> = {}) {
    if (workgroups <= 0) return;
    const key = `${b.sig}|${JSON.stringify(defs)}`;
    let v = this.variants.get(key);
    if (!v) {
      let code = preprocess(this.src, { ...defs, ...b.defs }).replace(/\/\/.*$/gm, '');
      // declare only the buffers this variant uses ('auto' layouts drop unused bindings)
      const used = b.entries.map((_, k) => k).filter((k) => new RegExp(`\\bb${k}\\b`).test(code));
      let decl = '@group(0) @binding(0) var<uniform> P: Params;\n';
      used.forEach((k, j) => (decl += `@group(0) @binding(${j + 1}) var<storage, read_write> b${k}: array<${b.half.has(k) ? 'f16' : 'u32'}>;\n`));
      if (used.some((k) => b.half.has(k)) && !/^\s*enable f16;/m.test(code)) code = 'enable f16;\n' + code;
      const pipe = pipeline(this.device, code + '\n' + decl, `${this.label} ${key}`);
      v = { pipe, groups: new BindGroups(this.device, pipe.getBindGroupLayout(0)), used };
      this.variants.set(key, v);
    }
    pass.setPipeline(v.pipe);
    pass.setBindGroup(0, v.groups.get([this.uniforms.binding(slot), ...v.used.map((k) => b.entries[k])]));
    const [x, y] = grid(this.device, workgroups);
    pass.dispatchWorkgroups(x, y);
  }
}

// Compile-time shape for rows of `dim` values (one pipeline per dim; PLaMo uses 1536 and 128):
// TPR threads per row, each holding PER values, WG threads per workgroup.
export function rowShape(dim: number) {
  let tpr = 32;
  while (tpr < 256 && tpr * 8 < dim) tpr *= 2;
  const wg = Math.max(64, tpr);
  const per = Math.ceil(dim / tpr);
  return { rowsPerWg: wg / tpr, defs: { DIM: `${dim}u`, TPR: `${tpr}u`, PER: `${per}u`, WG: `${wg}u` } as Record<string, string | true> };
}

// ---- rms_norm -----------------------------------------------------------------------------------

// Rows of a token-major activation buffer: element (t, h, i) at offset + t * tokenStride + h * headStride + i.
// half: the buffer holds f16 (offsets and strides in halves); only for `out`.
export type Rows = { buffer: GPUBuffer; offset?: number; tokenStride: number; headStride?: number; half?: boolean };

export function rowsSlice(r: Rows, n: number, heads: number, dim: number): Slice {
  const off = r.offset ?? 0;
  return { buffer: r.buffer, offset: off, size: (n - 1) * r.tokenStride + (heads - 1) * (r.headStride ?? dim) + dim, half: r.half };
}

export class RmsNorm {
  private k: Kernel;
  // subgroups: row sums by subgroupAdd (the device's subgroups must be <= 32 invocations and made
  // of consecutive ones)
  constructor(device: GPUDevice, slots = 256, private subgroups = false) {
    this.k = new Kernel(device, src, 'rms_norm', slots);
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  encode(
    pass: GPUComputePassEncoder,
    a: { x: Rows; out?: Rows; w: { buffer: GPUBuffer; offset?: number }; n: number; heads?: number; dim: number; eps?: number },
  ) {
    const heads = a.heads ?? 1;
    const out = a.out ?? a.x;
    const rows = a.n * heads;
    if (rows === 0) return;
    const b = this.k.bind({
      BUF_X: rowsSlice(a.x, a.n, heads, a.dim),
      BUF_O: rowsSlice(out, a.n, heads, a.dim),
      BUF_W: { buffer: a.w.buffer, offset: a.w.offset ?? 0, size: a.dim },
    });
    const s = this.k.params(
      [rows, heads, a.eps ?? 1e-6, b.base.BUF_X, a.x.tokenStride, a.x.headStride ?? a.dim, b.base.BUF_O, out.tokenStride, out.headStride ?? a.dim, b.base.BUF_W],
      ['u32', 'u32', 'f32'],
    );
    const { rowsPerWg, defs } = rowShape(a.dim);
    if (out.half) defs.OUT_F16 = true;
    if (this.subgroups) defs.SUBGROUPS = true;
    this.k.run(pass, b, s, Math.ceil(rows / rowsPerWg), defs);
  }
}
