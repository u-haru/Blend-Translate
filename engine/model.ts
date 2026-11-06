// PLaMo 3 Translate weights: GGUF (a Blob, e.g. the OPFS File the extension caches) -> GPU buffers.
import { type Gguf, parseGguf } from './gguf';
import { type QType, Weight } from './kernels/matvec';

export const HP = {
  layers: 16,
  dModel: 1536,
  heads: 16,
  headDim: 128,
  qkv: 2304, // q 2048 | k 128 | v 128
  ffn: 6144,
  vocab: 107520,
  window: 2048,
  eps: 1e-6,
} as const;

// full-attention layers (the others use the 2048-token sliding window)
export const isFull = (layer: number) => layer % 8 === 7;

export type Layer = {
  attnNorm: GPUBuffer;
  qkv: Weight;
  qNorm: GPUBuffer;
  kNorm: GPUBuffer;
  attnOut: Weight;
  postAttnNorm: GPUBuffer;
  ffnNorm: GPUBuffer;
  up: Weight;
  down: Weight;
  postFfnNorm: GPUBuffer;
};

export class Model {
  private constructor(
    readonly gguf: Gguf,
    readonly layers: Layer[],
    readonly tokEmbd: GPUBuffer, // Q4_K [vocab][1536]
    readonly outputNorm: GPUBuffer,
    readonly output: Weight,
  ) {}

  static async load(device: GPUDevice, file: Blob, onProgress?: (frac: number) => void): Promise<Model> {
    // the header (metadata incl. the 107k-token vocab, then the tensor table) fits in 16 MiB
    const gguf = parseGguf(new Uint8Array(await file.slice(0, 16 << 20).arrayBuffer()));
    const byName = new Map(gguf.tensors.map((t) => [t.name, t]));
    const total = gguf.tensors.reduce((a, t) => a + t.bytes, 0);
    let done = 0;
    const maxBinding = device.limits.maxStorageBufferBindingSize;

    const upload = async (name: string) => {
      const t = byName.get(name);
      if (!t) throw new Error(`tensor ${name} missing`);
      const start = gguf.dataStart + t.offset;
      const data = await file.slice(start, start + t.bytes).arrayBuffer();
      // +4 bytes of padding: Q6_K kernels may read the word after the last block
      const buf = device.createBuffer({ label: name, size: Math.ceil(t.bytes / 4) * 4 + 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const padded = t.bytes % 4 ? new Uint8Array(Math.ceil(t.bytes / 4) * 4) : new Uint8Array(data);
      if (t.bytes % 4) padded.set(new Uint8Array(data));
      device.queue.writeBuffer(buf, 0, padded);
      done += t.bytes;
      onProgress?.(done / total);
      return { buf, t };
    };
    const weight = async (name: string) => {
      const { buf, t } = await upload(name);
      if (t.type !== 'Q4_K' && t.type !== 'Q6_K') throw new Error(`${name}: unsupported type ${t.type}`);
      return new Weight(buf, t.type as QType, t.dims[0], t.dims[1], maxBinding);
    };
    const f32 = async (name: string) => (await upload(name)).buf;

    const layers: Layer[] = [];
    for (let l = 0; l < HP.layers; l++) {
      const p = `blk.${l}.`;
      layers.push({
        attnNorm: await f32(`${p}attn_norm.weight`),
        qkv: await weight(`${p}attn_qkv.weight`),
        qNorm: await f32(`${p}attn_q_norm.weight`),
        kNorm: await f32(`${p}attn_k_norm.weight`),
        attnOut: await weight(`${p}attn_output.weight`),
        postAttnNorm: await f32(`${p}post_attention_norm`),
        ffnNorm: await f32(`${p}ffn_norm.weight`),
        up: await weight(`${p}ffn_up.weight`),
        down: await weight(`${p}ffn_down.weight`),
        postFfnNorm: await f32(`${p}post_ffw_norm`),
      });
    }
    const tokEmbd = (await upload('token_embd.weight')).buf;
    const outputNorm = await f32('output_norm.weight');
    const output = await weight('output.weight');
    await device.queue.onSubmittedWorkDone();
    return new Model(gguf, layers, tokEmbd, outputNorm, output);
  }
}
