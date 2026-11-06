// Minimal GGUF reader: metadata and the tensor table (names, shapes, types, byte ranges).

export const GGML_TYPES: Record<number, { name: string; blockBytes: number; blockElems: number }> = {
  0: { name: 'F32', blockBytes: 4, blockElems: 1 },
  1: { name: 'F16', blockBytes: 2, blockElems: 1 },
  12: { name: 'Q4_K', blockBytes: 144, blockElems: 256 },
  14: { name: 'Q6_K', blockBytes: 210, blockElems: 256 },
};

export type TensorInfo = { name: string; dims: number[]; type: string; offset: number; bytes: number };
export type Gguf = { meta: Record<string, unknown>; tensors: TensorInfo[]; dataStart: number };

// Parses the header from the first bytes of the file; throws RangeError if `buf` is too short.
export function parseGguf(buf: Uint8Array): Gguf {
  const v = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const td = new TextDecoder();
  let p = 0;
  const u32 = () => ((p += 4), v.getUint32(p - 4, true));
  const u64 = () => ((p += 8), Number(v.getBigUint64(p - 8, true)));
  const str = () => {
    const n = u64();
    p += n;
    return td.decode(buf.subarray(p - n, p));
  };
  const val = (t: number): unknown => {
    switch (t) {
      case 0: return v.getUint8(p++);
      case 1: return v.getInt8(p++);
      case 2: return (p += 2), v.getUint16(p - 2, true);
      case 3: return (p += 2), v.getInt16(p - 2, true);
      case 4: return u32();
      case 5: return (p += 4), v.getInt32(p - 4, true);
      case 6: return (p += 4), v.getFloat32(p - 4, true);
      case 7: return !!v.getUint8(p++);
      case 8: return str();
      case 9: {
        const at = u32(), n = u64();
        const a: unknown[] = [];
        for (let i = 0; i < n; i++) a.push(val(at));
        return a;
      }
      case 10: return u64();
      case 11: return (p += 8), Number(v.getBigInt64(p - 8, true));
      case 12: return (p += 8), v.getFloat64(p - 8, true);
    }
    throw new Error(`unknown GGUF value type ${t}`);
  };
  if (td.decode(buf.subarray(0, 4)) !== 'GGUF') throw new Error('not a GGUF file');
  p = 4;
  u32(); // version
  const nTensors = u64(), nKv = u64();
  const meta: Record<string, unknown> = {};
  for (let i = 0; i < nKv; i++) {
    const k = str();
    meta[k] = val(u32());
  }
  const tensors: TensorInfo[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const dims = Array.from({ length: u32() }, u64);
    const typeId = u32();
    const offset = u64();
    const t = GGML_TYPES[typeId];
    const elems = dims.reduce((a, b) => a * b, 1);
    tensors.push({ name, dims, type: t?.name ?? `type${typeId}`, offset, bytes: t ? (elems / t.blockElems) * t.blockBytes : 0 });
  }
  const align = Number(meta['general.alignment'] ?? 32);
  return { meta, tensors, dataStart: Math.ceil(p / align) * align };
}
