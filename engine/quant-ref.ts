// CPU reference for the GPU kernels: straight ports of ggml's dequantize_row_q4_K / q6_K
// (ggml-quants.c), used only by tests.

export const f16 = (h: number) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
};

// Dequantizes weight row `row` (k values) of a tensor stored as consecutive rows of blocks.
export function dequantRow(type: 'Q4_K' | 'Q6_K', data: Uint8Array, row: number, k: number, out: Float64Array) {
  const v = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const nb = k / 256;
  if (type === 'Q4_K') {
    for (let b = 0; b < nb; b++) {
      const o = (row * nb + b) * 144;
      const d = f16(v.getUint16(o, true)), dmin = f16(v.getUint16(o + 2, true));
      const sc = data.subarray(o + 4, o + 16), q = data.subarray(o + 16, o + 144);
      const scaleMin = (j: number) =>
        j < 4
          ? [sc[j] & 63, sc[j + 4] & 63]
          : [(sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)];
      let y = b * 256, qi = 0;
      for (let j = 0, is = 0; j < 256; j += 64, is += 2) {
        const [s1, m1] = scaleMin(is), [s2, m2] = scaleMin(is + 1);
        for (let l = 0; l < 32; l++) out[y + l] = d * s1 * (q[qi + l] & 0xf) - dmin * m1;
        for (let l = 0; l < 32; l++) out[y + 32 + l] = d * s2 * (q[qi + l] >> 4) - dmin * m2;
        qi += 32;
        y += 64;
      }
    }
  } else {
    for (let b = 0; b < nb; b++) {
      const o = (row * nb + b) * 210;
      const d = f16(v.getUint16(o + 208, true));
      for (let h = 0; h < 2; h++) {
        const ql = o + 64 * h, qh = o + 128 + 32 * h, sc = o + 192 + 8 * h, y = b * 256 + 128 * h;
        for (let l = 0; l < 32; l++) {
          const is = l >> 4, H = data[qh + l];
          const q1 = ((data[ql + l] & 0xf) | (((H >> 0) & 3) << 4)) - 32;
          const q2 = ((data[ql + l + 32] & 0xf) | (((H >> 2) & 3) << 4)) - 32;
          const q3 = ((data[ql + l] >> 4) | (((H >> 4) & 3) << 4)) - 32;
          const q4 = ((data[ql + l + 32] >> 4) | (((H >> 6) & 3) << 4)) - 32;
          out[y + l] = d * v.getInt8(sc + is) * q1;
          out[y + l + 32] = d * v.getInt8(sc + is + 2) * q2;
          out[y + l + 64] = d * v.getInt8(sc + is + 4) * q3;
          out[y + l + 96] = d * v.getInt8(sc + is + 6) * q4;
        }
      }
    }
  }
}

// Q4_K only: dmin * min of each 32-value sub-block of a row (weights are d*sc*q - this), for
// checking kernels that apply the min term to a precomputed input sum.
export function q4kMins(data: Uint8Array, row: number, k: number, out: Float64Array) {
  const v = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const nb = k / 256;
  for (let b = 0; b < nb; b++) {
    const o = (row * nb + b) * 144;
    const dmin = f16(v.getUint16(o + 2, true));
    const sc = data.subarray(o + 4, o + 16);
    for (let j = 0; j < 8; j++) out[b * 8 + j] = dmin * (j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
  }
}
