// Shared helpers for kernel wrappers.

// ggml's WGSL preprocessor subset: #ifdef/#ifndef/#else/#endif (nestable) and NAME=value defines
// (whole-word substitution). A define given as `true` only switches #ifdef.
export function preprocess(src: string, defs: Record<string, string | number | true>) {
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
export class Uniforms {
  readonly buffer: GPUBuffer;
  constructor(private device: GPUDevice, readonly slots: number, label = 'uniforms') {
    this.buffer = device.createBuffer({ label, size: slots * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }
  set(slot: number, values: ArrayLike<number>, kinds: ('u32' | 'f32' | 'i32')[] = []) {
    const b = new ArrayBuffer(Math.ceil((values.length * 4) / 16) * 16);
    const v = new DataView(b);
    for (let i = 0; i < values.length; i++) {
      const k = kinds[i] ?? 'u32';
      if (k === 'f32') v.setFloat32(i * 4, values[i], true);
      else if (k === 'i32') v.setInt32(i * 4, values[i], true);
      else v.setUint32(i * 4, values[i], true);
    }
    this.device.queue.writeBuffer(this.buffer, slot * 256, b);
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
