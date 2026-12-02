// SwiGLU (wgsl/swiglu.wgsl): g[t][i] = silu(u[t][i]) * u[t][ff + i], gate = FIRST half
// (u = ffn_up output [n][2 * ff], ff 6144 -> g [n][ff]).
import src from '../wgsl/swiglu.wgsl' with { type: 'text' };
import { Kernel } from './rms_norm';

export class SwiGlu {
  private k: Kernel;
  constructor(device: GPUDevice, slots = 64) {
    this.k = new Kernel(device, src, 'swiglu', slots);
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  encode(
    pass: GPUComputePassEncoder,
    // g.half: g is f16 (offset and stride in halves)
    a: { u: { buffer: GPUBuffer; offset?: number; stride?: number }; g: { buffer: GPUBuffer; offset?: number; stride?: number; half?: boolean }; n: number; ff: number },
  ) {
    if (a.n === 0) return;
    const us = a.u.stride ?? 2 * a.ff, gs = a.g.stride ?? a.ff;
    const b = this.k.bind({
      BUF_U: { buffer: a.u.buffer, offset: a.u.offset ?? 0, size: (a.n - 1) * us + 2 * a.ff },
      BUF_G: { buffer: a.g.buffer, offset: a.g.offset ?? 0, size: (a.n - 1) * gs + a.ff, half: a.g.half },
    });
    const s = this.k.params([a.n * a.ff, a.ff, b.base.BUF_U, us, b.base.BUF_G, gs]);
    this.k.run(pass, b, s, Math.ceil((a.n * a.ff) / 128), a.g.half ? { OUT_F16: true } : {});
  }
}
