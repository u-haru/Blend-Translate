// Embedding lookup (wgsl/get_rows_q4k.wgsl): out[t] = dequant(table row ids[t]) for a Q4_K table in
// ggml block layout (token_embd: rows of k = 1536 values = 6 blocks of 144 bytes, 107520 rows,
// 92.9 MB - fits one binding even at the default 128 MiB limit).
import src from '../wgsl/get_rows_q4k.wgsl' with { type: 'text' };
import { Kernel } from './rms_norm';

export class GetRowsQ4K {
  private k: Kernel;
  constructor(device: GPUDevice, slots = 64) {
    this.k = new Kernel(device, src, 'get_rows_q4k', slots);
  }

  // Call once per step (before encoding): uniform slots are handed out in encode order.
  reset() {
    this.k.reset();
  }

  encode(
    pass: GPUComputePassEncoder,
    a: {
      table: { buffer: GPUBuffer; offset?: number /* bytes, multiple of 4 */; rows: number; k: number };
      ids: { buffer: GPUBuffer; offset?: number }; // u32 per token
      out: { buffer: GPUBuffer; offset?: number; stride?: number };
      n: number;
    },
  ) {
    if (a.n === 0) return;
    const kb = a.table.k / 256;
    const os = a.out.stride ?? a.table.k;
    const b = this.k.bind({
      BUF_W: { buffer: a.table.buffer, offset: (a.table.offset ?? 0) / 4, size: a.table.rows * kb * 36 },
      BUF_IDS: { buffer: a.ids.buffer, offset: a.ids.offset ?? 0, size: a.n },
      BUF_O: { buffer: a.out.buffer, offset: a.out.offset ?? 0, size: (a.n - 1) * os + a.table.k },
    });
    const total = a.n * kb * 32;
    const s = this.k.params([total, kb, a.table.rows, b.base.BUF_IDS, b.base.BUF_W, b.base.BUF_O, os]);
    this.k.run(pass, b, s, Math.ceil(total / 64));
  }
}
