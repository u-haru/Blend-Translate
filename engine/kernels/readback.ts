// Fast GPU -> CPU readback of a few u32 values < 2^24 (the chosen token ids), wgsl/readback.wgsl.
//
// 'canvas' mode (default): a compute shader writes value i into pixel i of a WebGPU OffscreenCanvas
// texture (rgba8unorm, STORAGE_BINDING; 24 bits in r, g, b); after queue.submit, read() takes the
// frame with transferToImageBitmap(), draws it into a 2D OffscreenCanvas (willReadFrequently) and
// getImageData()s it. That call blocks until the GPU work submitted before it has finished, and
// costs well under a millisecond, where mapAsync costs ~3 ms per call in Chrome. Works in
// dedicated workers (OffscreenCanvas).
// 'map' mode (fallback, chosen by create() when the canvas path is unavailable or fails its self
// test): the values are copied to a storage buffer, resolve() copies that into a MAP_READ buffer,
// and readAsync() maps it.
//
// Use per step:
//   rb.encode(pass, ids, offset, count);   // inside a compute pass, after the kernel writing ids
//   pass.end(); rb.resolve(encoder);        // (no-op in canvas mode)
//   device.queue.submit([encoder.finish()]);
//   const v = rb.sync ? rb.read() : await rb.readAsync();
// One encode per submit (a later encode before the read overwrites the earlier values).
import src from '../wgsl/readback.wgsl' with { type: 'text' };
import { BindGroups, pipeline, preprocess, Uniforms } from './common';

export class Readback {
  readonly mode: 'canvas' | 'map';
  private pipe: GPUComputePipeline;
  private uniforms: Uniforms;
  private slot = 0;
  private count = 0;
  // canvas mode
  private ctx: GPUCanvasContext | null = null;
  private canvas: OffscreenCanvas | null = null;
  private ctx2d: OffscreenCanvasRenderingContext2D | null = null;
  // map mode
  private stage: GPUBuffer | null = null;
  private mapBuf: GPUBuffer | null = null;
  private groups: BindGroups | null = null;

  // Tries the canvas path (with a self test) unless forceMap; falls back to mapAsync.
  static async create(device: GPUDevice, capacity = 64, forceMap = false): Promise<Readback> {
    if (!forceMap && typeof OffscreenCanvas !== 'undefined') {
      device.pushErrorScope('validation');
      try {
        const rb = new Readback(device, capacity, 'canvas');
        const ok = await rb.selfTest();
        const err = await device.popErrorScope();
        if (err) console.warn('readback: canvas path failed validation, using mapAsync:', err.message);
        if (ok && !err) return rb;
        rb.destroy();
      } catch (e) {
        await device.popErrorScope().catch(() => null);
        console.warn('readback: canvas path unavailable, using mapAsync', e);
      }
    }
    return new Readback(device, capacity, 'map');
  }

  private constructor(
    private device: GPUDevice,
    readonly capacity: number,
    mode: 'canvas' | 'map',
  ) {
    this.mode = mode;
    this.uniforms = new Uniforms(device, 8, 'readback params');
    this.pipe = pipeline(device, preprocess(src, mode === 'canvas' ? { TEX: true } : {}), `readback ${mode}`);
    if (mode === 'canvas') {
      this.canvas = new OffscreenCanvas(capacity, 1);
      const ctx = this.canvas.getContext('webgpu') as GPUCanvasContext | null;
      if (!ctx) throw new Error('no webgpu canvas context');
      ctx.configure({ device, format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING, alphaMode: 'premultiplied' });
      this.ctx = ctx;
      const c2 = new OffscreenCanvas(capacity, 1).getContext('2d', { willReadFrequently: true });
      if (!c2) throw new Error('no 2d canvas context');
      c2.globalCompositeOperation = 'copy';
      this.ctx2d = c2;
    } else {
      this.stage = device.createBuffer({ label: 'readback stage', size: capacity * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      this.mapBuf = device.createBuffer({ label: 'readback map', size: capacity * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.groups = new BindGroups(device, this.pipe.getBindGroupLayout(0));
    }
  }

  get sync() {
    return this.mode === 'canvas';
  }

  // Records the copy of src[offset .. offset + count) (u32 elements) into an open compute pass.
  encode(pass: GPUComputePassEncoder, src: GPUBuffer, offset: number, count: number) {
    if (count > this.capacity) throw new Error(`readback: count ${count} > capacity ${this.capacity}`);
    this.count = count;
    const L = this.device.limits;
    let srcBinding: GPUBufferBinding = { buffer: src };
    let off = offset;
    if (src.size > L.maxStorageBufferBindingSize) {
      const start = Math.floor((offset * 4) / L.minStorageBufferOffsetAlignment) * L.minStorageBufferOffsetAlignment;
      srcBinding = { buffer: src, offset: start, size: Math.min(src.size - start, offset * 4 - start + count * 4) };
      off = offset - start / 4;
    }
    const s = this.slot;
    this.slot = (this.slot + 1) % 8;
    this.uniforms.set(s, [off, count]);
    pass.setPipeline(this.pipe);
    if (this.ctx) {
      const tex = this.ctx.getCurrentTexture();
      // the canvas hands out a new texture after every transferToImageBitmap: no caching
      pass.setBindGroup(
        0,
        this.device.createBindGroup({
          layout: this.pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: this.uniforms.binding(s, 16) },
            { binding: 1, resource: srcBinding },
            { binding: 2, resource: tex.createView() },
          ],
        }),
      );
    } else {
      pass.setBindGroup(0, this.groups!.get([this.uniforms.binding(s, 16), srcBinding, { buffer: this.stage! }]));
    }
    pass.dispatchWorkgroups(Math.ceil(count / 64));
  }

  // After the pass that encode() went into has ended; map mode copies into the mappable buffer.
  resolve(encoder: GPUCommandEncoder) {
    if (this.stage && this.count) encoder.copyBufferToBuffer(this.stage, 0, this.mapBuf!, 0, this.count * 4);
  }

  // Canvas mode, after queue.submit: blocks until the GPU is done and returns the values.
  read(): Uint32Array {
    if (!this.canvas || !this.ctx2d) throw new Error('readback: read() needs canvas mode; use readAsync()');
    const bmp = this.canvas.transferToImageBitmap();
    this.ctx2d.drawImage(bmp, 0, 0);
    bmp.close();
    const out = new Uint32Array(this.count);
    if (!this.count) return out;
    const px = this.ctx2d.getImageData(0, 0, this.count, 1).data;
    for (let i = 0; i < this.count; i++) out[i] = px[4 * i] | (px[4 * i + 1] << 8) | (px[4 * i + 2] << 16);
    return out;
  }

  async readAsync(): Promise<Uint32Array> {
    if (this.sync) return this.read();
    const n = this.count;
    if (!n) return new Uint32Array(0);
    await this.mapBuf!.mapAsync(GPUMapMode.READ, 0, n * 4);
    const out = new Uint32Array(this.mapBuf!.getMappedRange(0, n * 4).slice(0));
    this.mapBuf!.unmap();
    return out;
  }

  destroy() {
    this.ctx?.unconfigure();
    this.stage?.destroy();
    this.mapBuf?.destroy();
    this.uniforms.buffer.destroy();
  }

  // Round trip of known values through the canvas path (twice: the second frame uses a new texture).
  private async selfTest() {
    const n = Math.min(this.capacity, 8);
    const buf = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    try {
      for (const vals of [
        [0, 1, 0xffffff, 0x123456, 0xabcdef, 107519, 255, 0x800080],
        [0x7f7f7f, 2, 0x010203, 65536, 0xfffffe, 16, 0x808080, 3],
      ]) {
        const v = new Uint32Array(vals.slice(0, n));
        this.device.queue.writeBuffer(buf, 16, v);
        const e = this.device.createCommandEncoder();
        const p = e.beginComputePass();
        this.encode(p, buf, 4, n);
        p.end();
        this.device.queue.submit([e.finish()]);
        const got = this.read();
        if (got.some((x, i) => x !== v[i])) {
          console.warn('readback: canvas self test failed', [...got], [...v]);
          return false;
        }
      }
      return true;
    } finally {
      buf.destroy();
    }
  }
}
