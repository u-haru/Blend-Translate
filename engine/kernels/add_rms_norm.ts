// Post-norm residual add (wgsl/add_rms_norm.wgsl):
//   x[t] += rms_norm(y[t]) * w
// and optionally, fused, the next pre-norm of the updated residual:
//   h[t] = rms_norm(x[t]) * next.w
// (x = x + rmsnorm(o) * post_attention_norm; h = rmsnorm(x) * ffn_norm, and likewise after ffn_down
// with post_ffw_norm and the next layer's attn_norm / output_norm.)
import src from '../wgsl/add_rms_norm.wgsl' with { type: 'text' };
import { Kernel, rowShape, type Slice } from './rms_norm';

// token t at offset + t * stride; half: f16 values (offset, stride in halves), only for next.out
export type Vec = { buffer: GPUBuffer; offset?: number; stride: number; half?: boolean };

export class AddRmsNorm {
  private k: Kernel;
  constructor(device: GPUDevice, slots = 256, private subgroups = false) { // see RmsNorm
    this.k = new Kernel(device, src, 'add_rms_norm', slots);
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  encode(
    pass: GPUComputePassEncoder,
    a: {
      x: Vec;
      y: Vec;
      w: { buffer: GPUBuffer; offset?: number };
      n: number;
      dim: number;
      eps?: number;
      next?: { w: { buffer: GPUBuffer; offset?: number }; out: Vec };
    },
  ) {
    if (a.n === 0) return;
    const sl = (v: Vec): Slice => ({ buffer: v.buffer, offset: v.offset ?? 0, size: (a.n - 1) * v.stride + a.dim, half: v.half });
    const arrays: Record<string, Slice> = {
      BUF_X: sl(a.x),
      BUF_Y: sl(a.y),
      BUF_W: { buffer: a.w.buffer, offset: a.w.offset ?? 0, size: a.dim },
    };
    if (a.next) {
      arrays.BUF_W2 = { buffer: a.next.w.buffer, offset: a.next.w.offset ?? 0, size: a.dim };
      arrays.BUF_H = sl(a.next.out);
    }
    const b = this.k.bind(arrays);
    const s = this.k.params(
      [a.n, a.eps ?? 1e-6, b.base.BUF_X, a.x.stride, b.base.BUF_Y, a.y.stride, b.base.BUF_W, b.base.BUF_H ?? 0, a.next?.out.stride ?? 0, b.base.BUF_W2 ?? 0],
      ['u32', 'f32'],
    );
    const { rowsPerWg, defs } = rowShape(a.dim);
    if (a.next) defs.NEXT = true;
    if (a.next?.out.half) defs.OUT_F16 = true;
    if (this.subgroups) defs.SUBGROUPS = true;
    this.k.run(pass, b, s, Math.ceil(a.n / rowsPerWg), defs);
  }
}
