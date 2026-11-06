// Row argmax (wgsl/argmax.wgsl): out[r] = index of the max of row r (n floats), ties -> lowest
// index, NaN ignored (a row of only NaN gives 0xFFFFFFFF). Two dispatches: chunks of 4096 values
// per workgroup into a scratch buffer owned by the wrapper, then one workgroup per row.
import src from '../wgsl/argmax.wgsl' with { type: 'text' };
import { Kernel } from './rms_norm';

const CHUNK = 4096;

export class Argmax {
  private k: Kernel;
  private scratch: GPUBuffer | null = null;

  constructor(
    private device: GPUDevice,
    slots = 64,
  ) {
    this.k = new Kernel(device, src, 'argmax', slots);
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  encode(
    pass: GPUComputePassEncoder,
    a: { x: { buffer: GPUBuffer; offset?: number; stride?: number }; rows: number; n: number; out: { buffer: GPUBuffer; offset?: number } },
  ) {
    if (a.rows === 0) return;
    const chunks = Math.ceil(a.n / CHUNK);
    const words = a.rows * chunks * 2;
    // Several encodes in one pass share the scratch: the dispatches run in order, so that is safe.
    if (!this.scratch || this.scratch.size < words * 4) {
      this.scratch?.destroy();
      this.scratch = this.device.createBuffer({ label: 'argmax scratch', size: Math.max(words * 4, 64 * 1024), usage: GPUBufferUsage.STORAGE });
    }
    const st = a.x.stride ?? a.n;
    const b = this.k.bind({
      BUF_IN: { buffer: a.x.buffer, offset: a.x.offset ?? 0, size: (a.rows - 1) * st + a.n },
      BUF_S: { buffer: this.scratch, offset: 0, size: words },
      BUF_OUT: { buffer: a.out.buffer, offset: a.out.offset ?? 0, size: a.rows },
    });
    const s = this.k.params([a.rows, a.n, b.base.BUF_IN, st, b.base.BUF_OUT, chunks, CHUNK, 0xff800000]);
    this.k.run(pass, b, s, a.rows * chunks);
    this.k.run(pass, b, s, a.rows, { PASS2: true });
  }
}
