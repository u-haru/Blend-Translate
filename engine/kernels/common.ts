// Shared helpers for kernel wrappers.

// ggml's WGSL preprocessor subset: #ifdef/#ifndef/#else/#endif (nestable) and NAME=value defines
// (whole-word substitution). A define given as `true` only switches #ifdef.
// NAGA is defined for every shader in Firefox, whose WGSL compiler (naga) needs workarounds.
export const NAGA = typeof navigator !== 'undefined' && /Firefox\//.test(navigator.userAgent);

export function preprocess(src: string, defs: Record<string, string | number | true>) {
  if (NAGA) defs = { NAGA: true, ...defs };
  const out: string[] = [];
  const stack: boolean[] = [];
  for (const line of src.split('\n')) {
    const m = line.match(/^\s*#(ifdef|ifndef|endif|else)\b\s*(\w*)/);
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
  for (const [k, v] of Object.entries(defs)) if (v !== true) s = s.replace(new RegExp(`\\b${k}\\b`, 'g'), String(v));
  return s;
}

// WGSL sources are bundled as strings (bun: `import src from '../wgsl/x.wgsl' with { type: 'text' }`).
export function pipeline(device: GPUDevice, code: string, label: string) {
  return device.createComputePipeline({ label, layout: 'auto', compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' } });
}

// Splits a workgroup count over x/y when it exceeds the per-dimension limit (65535 by default).
export function grid(device: GPUDevice, workgroups: number): [number, number] {
  const max = device.limits.maxComputeWorkgroupsPerDimension;
  const x = Math.min(workgroups, max);
  return [x, Math.ceil(workgroups / x)];
}

// A ring of 256-byte uniform slots, so one wrapper can be encoded many times in a pass with
// different scalars. Write with `set(slot, values)`, bind with `binding(slot)`.
//
// With Uniforms.deferred (the engine sets it), set() only fills a CPU copy and Uniforms.flushAll()
// uploads every changed range with one writeBuffer per instance just before the submit: a step sets
// ~300 uniform slots, and a small writeBuffer costs ~1µs in Chrome but ~25µs in Firefox (~7ms a step).
export class Uniforms {
  static deferred = false;
  private static pending = new Set<Uniforms>();
  static flushAll() {
    for (const u of Uniforms.pending) u.flush();
    Uniforms.pending.clear();
  }

  readonly buffer: GPUBuffer;
  private cpu: ArrayBuffer;
  private view: DataView;
  private lo = Infinity;
  private hi = 0;
  constructor(private device: GPUDevice, readonly slots: number, label = 'uniforms') {
    this.buffer = device.createBuffer({ label, size: slots * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.cpu = new ArrayBuffer(slots * 256);
    this.view = new DataView(this.cpu);
  }
  set(slot: number, values: ArrayLike<number>, kinds: ('u32' | 'f32' | 'i32')[] = []) {
    if (slot >= this.slots) throw new Error(`${this.buffer.label}: uniform slot ${slot} of ${this.slots} (too many encodes in one submit)`);
    const at = slot * 256, v = this.view;
    for (let i = 0; i < values.length; i++) {
      const k = kinds[i] ?? 'u32';
      if (k === 'f32') v.setFloat32(at + i * 4, values[i], true);
      else if (k === 'i32') v.setInt32(at + i * 4, values[i], true);
      else v.setUint32(at + i * 4, values[i], true);
    }
    const end = at + Math.ceil((values.length * 4) / 16) * 16;
    if (!Uniforms.deferred) return this.device.queue.writeBuffer(this.buffer, at, this.cpu, at, end - at);
    this.lo = Math.min(this.lo, at);
    this.hi = Math.max(this.hi, end);
    Uniforms.pending.add(this);
  }
  private flush() {
    if (this.hi > this.lo) this.device.queue.writeBuffer(this.buffer, this.lo, this.cpu, this.lo, this.hi - this.lo);
    this.lo = Infinity;
    this.hi = 0;
  }
  binding(slot: number, size = 256): GPUBufferBinding {
    return { buffer: this.buffer, offset: slot * 256, size };
  }
}

// Bind groups cached by a key built from what they bind.
export class BindGroups {
  private cache = new Map<string, GPUBindGroup>();
  private ids = new WeakMap<GPUBuffer, number>();
  private next = 0;
  constructor(private device: GPUDevice, private layout: GPUBindGroupLayout) {}
  get(entries: GPUBufferBinding[]): GPUBindGroup {
    const key = entries.map((e) => `${this.id(e.buffer)}:${e.offset ?? 0}:${e.size ?? -1}`).join('|');
    let bg = this.cache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({ layout: this.layout, entries: entries.map((resource, binding) => ({ binding, resource })) });
      this.cache.set(key, bg);
    }
    return bg;
  }
  private id(b: GPUBuffer) {
    let i = this.ids.get(b);
    if (i === undefined) this.ids.set(b, (i = this.next++));
    return i;
  }
}
