// GPU -> CPU readback of a few u32 values (the chosen token ids) with mapAsync.
//
//   rb.copy(encoder, ids, offset, count);   // outside a compute pass, after the kernel writing ids
//   device.queue.submit([encoder.finish()]);
//   const v = await rb.read();
//
// A mapAsync round trip costs ~3ms in Chrome and ~100ms in Firefox; the engine hides it by keeping
// several submits in flight, one Readback each (a Readback can't be reused until its read is done).
export class Readback {
  private buf: GPUBuffer;
  private count = 0;

  constructor(device: GPUDevice, readonly capacity: number) {
    this.buf = device.createBuffer({ label: 'readback', size: capacity * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  // Copies src[offset .. offset + count) (u32 elements; src needs COPY_SRC). At least one value is
  // always copied, so read() always waits for the GPU (and yields to the event loop).
  copy(encoder: GPUCommandEncoder, src: GPUBuffer, offset: number, count: number) {
    if (count > this.capacity) throw new Error(`readback: count ${count} > capacity ${this.capacity}`);
    this.count = count;
    encoder.copyBufferToBuffer(src, offset * 4, this.buf, 0, Math.max(1, count) * 4);
  }

  // After the submit that copy() went into: resolves once the GPU work before it is done.
  async read(): Promise<Uint32Array> {
    await this.buf.mapAsync(GPUMapMode.READ, 0, Math.max(1, this.count) * 4);
    const out = new Uint32Array(this.buf.getMappedRange(0, Math.max(1, this.count) * 4).slice(0, this.count * 4));
    this.buf.unmap();
    return out;
  }

  destroy() {
    this.buf.destroy();
  }
}
