// CPU reference of the PLaMo 3 Translate 0.8B forward pass (engine/SPEC.md "Model" / "Forward
// pass"): the arbiter for the WebGPU kernels and engine. Plain TypeScript for bun, f32 storage,
// f64 accumulation, weights dequantized row by row (engine/quant-ref.ts) as they are used.
//
//   const m = await RefModel.load('.native/model.gguf');
//   const s = m.newSequence();
//   const logits = s.forward(promptIds, (name, data, pos) => ...);  // logits of the last token
//   const next = s.forward([argmax(logits)]);
//
// The two heavy loops (matmuls, attention) run on a pool of workers (engine/ref/worker.ts) that
// share the weights and activations through SharedArrayBuffers; forward() stays synchronous (the
// main thread blocks with Atomics.wait). Everything else (norms, RoPE, residuals) is here.

import { openSync, readSync, closeSync, fstatSync } from 'node:fs';
import { cpus } from 'node:os';
import { parseGguf, type Gguf, type TensorInfo } from '../gguf';
import { dequantRow } from '../quant-ref';
import { items, run, type Job, type WType } from './kernels';

export type Capture = (name: string, data: Float32Array, token: number) => void;

export interface RefSeq {
  // Runs `tokens` at the next positions of this sequence (appending to its KV cache) and returns
  // the logits (vocab 107520) of the last one. `capture(name, data, pos)` gets every intermediate
  // of every token (a copy; `pos` = the token's absolute position) under llama.cpp's names with
  // the layer suffix, see the list in RefModel.forwardChunk.
  forward(tokens: number[], capture?: Capture): Float32Array;
  readonly pos: number; // number of tokens processed so far
}

type Mat = { type: WType; w: Uint8Array; K: number; N: number };
type Layer = {
  attn_norm: Float32Array;
  attn_qkv: Mat;
  attn_q_norm: Float32Array;
  attn_k_norm: Float32Array;
  attn_output: Mat;
  post_attention_norm: Float32Array;
  ffn_norm: Float32Array;
  ffn_up: Mat;
  ffn_down: Mat;
  post_ffw_norm: Float32Array;
};

// Per-layer RoPE parameters (llama.cpp: llama_model_plamo3::graph -> ggml_rope_ext, NEOX).
export type Rope = {
  base: number;
  freqScale: number;
  extFactor: number;
  attnFactor: number;
  corrLo: number;
  corrHi: number;
  mscale: number; // cos/sin multiplier actually applied: attnFactor * (1 + 0.1 ln(1/freqScale)) if extFactor != 0
};

const D = 128; // head dim (q, k, v)

const shared = (n: number) => new Float32Array(new SharedArrayBuffer(n * 4));

// ggml_rope_yarn_corr_dims (ggml.c) for n_dims = 128.
function corrDims(nCtxOrig: number, base: number, betaFast: number, betaSlow: number): [number, number] {
  const dim = (r: number) => (D * Math.log(nCtxOrig / (r * 2 * Math.PI))) / (2 * Math.log(base));
  return [Math.max(0, Math.floor(dim(betaFast))), Math.min(D - 1, Math.ceil(dim(betaSlow)))];
}

// cos/sin (already times mscale) for dimension pairs i = 0..63 at position pos: rope_yarn and
// ggml_rope_cache_init (ggml-cpu/ops.cpp), in f64 (ggml computes theta_extrap iteratively in f32).
export function ropeCosSin(r: Rope, pos: number, cos: Float64Array, sin: Float64Array) {
  for (let i = 0; i < D / 2; i++) {
    const thetaExtrap = pos * Math.pow(r.base, (-2 * i) / D);
    const thetaInterp = r.freqScale * thetaExtrap;
    let theta = thetaInterp;
    if (r.extFactor !== 0) {
      const y = (i - r.corrLo) / Math.max(0.001, r.corrHi - r.corrLo); // ggml: i0/2 with i0 = 2i
      const mix = (1 - Math.min(1, Math.max(0, y))) * r.extFactor;
      theta = thetaInterp * (1 - mix) + thetaExtrap * mix;
    }
    cos[i] = Math.cos(theta) * r.mscale;
    sin[i] = Math.sin(theta) * r.mscale;
  }
}

// NEOX rotation of one 128-vector in place: dim i pairs with i + 64.
function rope(x: Float32Array, o: number, cos: Float64Array, sin: Float64Array) {
  for (let i = 0; i < D / 2; i++) {
    const x0 = x[o + i], x1 = x[o + i + D / 2];
    x[o + i] = x0 * cos[i] - x1 * sin[i];
    x[o + i + D / 2] = x0 * sin[i] + x1 * cos[i];
  }
}

// dst[do..do+len) = src[so..so+len) / sqrt(mean(src²) + eps) * w
function rmsnorm(src: Float32Array, so: number, len: number, w: Float32Array, eps: number, dst: Float32Array, dO: number) {
  let ss = 0;
  for (let i = 0; i < len; i++) ss += src[so + i] * src[so + i];
  const r = 1 / Math.sqrt(ss / len + eps);
  for (let i = 0; i < len; i++) dst[dO + i] = src[so + i] * r * w[i];
}

class Pool {
  private workers: Worker[] = [];
  private ctl = new Int32Array(new SharedArrayBuffer(16));
  constructor(threads: number) {
    for (let i = 0; i < threads; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url).href);
      (w as unknown as { unref(): void }).unref(); // do not keep the process alive
      this.workers.push(w);
    }
  }
  run(job: Job) {
    const ctl = this.ctl, W = this.workers.length;
    // Small jobs are not worth the round trip.
    if (W === 0 || items(job) < 4) {
      let i = 0;
      run(job, () => i++);
      return;
    }
    Atomics.store(ctl, 0, 0);
    Atomics.store(ctl, 1, 0);
    Atomics.store(ctl, 2, 0);
    for (const w of this.workers) w.postMessage({ job, ctl });
    run(job, () => Atomics.add(ctl, 1, 1)); // the main thread helps
    for (let d; (d = Atomics.load(ctl, 0)) < W; ) Atomics.wait(ctl, 0, d, 1000);
    if (Atomics.load(ctl, 2)) throw new Error('ref worker failed');
  }
  close() {
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }
}

export type LoadOptions = {
  threads?: number; // worker threads (default min(16, cores - 1); 0 = main thread only)
  chunk?: number; // max tokens per pass through the layers (default 256)
  // Test only: mimic llama.cpp's CPU backend roundings (matmul inputs to q8_K, q/k/v to f16 as in
  // its f16 KV cache + flash attention) to separate rounding noise from math differences.
  emulateLlamaCpu?: boolean;
  // Test only: ignore the sliding window (every layer attends to the full context).
  noWindow?: boolean;
};

export class RefModel {
  readonly nLayer: number;
  readonly dModel: number;
  readonly nHead: number;
  readonly nFf: number;
  readonly nVocab: number;
  readonly eps: number;
  readonly window: number;
  readonly isSwa: boolean[];
  readonly ropes: Rope[]; // per layer
  readonly layers: Layer[];
  readonly tokEmbd: Mat;
  readonly outputNorm: Float32Array;
  readonly output: Mat;
  readonly chunk: number; // max tokens per pass through the layers
  emulate: boolean; // test knob, see LoadOptions.emulateLlamaCpu (may be changed between calls)
  noWindow: boolean; // test knob, see LoadOptions.noWindow
  private pool: Pool;

  private constructor(readonly gguf: Gguf, data: Uint8Array, opts: LoadOptions) {
    const m = gguf.meta;
    const num = (k: string, d?: number) => {
      const v = m[`plamo3.${k}`];
      if (v === undefined && d === undefined) throw new Error(`missing plamo3.${k}`);
      return v === undefined ? d! : Number(v);
    };
    this.nLayer = num('block_count');
    this.dModel = num('embedding_length');
    this.nHead = num('attention.head_count');
    this.nFf = num('feed_forward_length');
    this.eps = num('attention.layer_norm_rms_epsilon');
    this.window = num('attention.sliding_window');
    if (num('attention.head_count_kv') !== 1 || num('attention.key_length') !== D || num('attention.value_length') !== D)
      throw new Error('expected MQA with head_dim 128');
    // llama_hparams::set_swa_pattern(n_pattern, dense_first = false)
    const pattern = num('attention.sliding_window_pattern');
    this.isSwa = Array.from({ length: this.nLayer }, (_, l) => l % pattern < pattern - 1);
    // RoPE (llama-model.cpp load_hparams, llama-context.cpp cparams, plamo3.cpp): full layers use
    // the trained YaRN scaling, SWA layers base freq_base_swa and freq_scale_train_swa = 1.
    if (m['plamo3.rope.scaling.type'] !== 'yarn') throw new Error('expected yarn rope scaling');
    const factor = num('rope.scaling.factor');
    const nCtxOrig = num('rope.scaling.original_context_length');
    const betaFast = num('rope.scaling.yarn_beta_fast', 32), betaSlow = num('rope.scaling.yarn_beta_slow', 1);
    const extFactor: number = 1; // cparams.yarn_ext_factor: 1 for YaRN
    // cparams.yarn_attn_factor = get_mscale(factor, 1) / (1 + 0.1 ln factor) * rope_attn_factor (= 1)
    const getMscale = (s: number) => (s <= 1 ? 1 : 0.1 * Math.log(s) + 1);
    const attnFactor = getMscale(factor) / (1 + 0.1 * Math.log(factor));
    const mk = (base: number, freqScale: number): Rope => {
      const [corrLo, corrHi] = corrDims(nCtxOrig, base, betaFast, betaSlow);
      const mscale = attnFactor * (extFactor !== 0 ? 1 + 0.1 * Math.log(1 / freqScale) : 1);
      return { base, freqScale, extFactor, attnFactor, corrLo, corrHi, mscale };
    };
    const full = mk(num('rope.freq_base'), 1 / factor), swa = mk(num('rope.freq_base_swa'), 1);
    this.ropes = this.isSwa.map((s) => (s ? swa : full));

    const byName = new Map<string, TensorInfo>(gguf.tensors.map((t) => [t.name, t]));
    const raw = (name: string) => {
      const t = byName.get(name);
      if (!t) throw new Error(`missing tensor ${name}`);
      return { t, bytes: data.subarray(t.offset, t.offset + t.bytes) };
    };
    const vec = (name: string) => {
      const { t, bytes } = raw(name);
      if (t.type !== 'F32') throw new Error(`${name}: expected F32`);
      return new Float32Array(bytes.buffer, bytes.byteOffset, t.dims[0]);
    };
    const mat = (name: string): Mat => {
      const { t, bytes } = raw(name);
      if (t.type !== 'Q4_K' && t.type !== 'Q6_K' && t.type !== 'F32') throw new Error(`${name}: type ${t.type}`);
      return { type: t.type, w: bytes, K: t.dims[0], N: t.dims[1] };
    };
    this.tokEmbd = mat('token_embd.weight');
    this.nVocab = this.tokEmbd.N;
    this.outputNorm = vec('output_norm.weight');
    this.output = byName.has('output.weight') ? mat('output.weight') : this.tokEmbd;
    this.layers = Array.from({ length: this.nLayer }, (_, l) => {
      const p = `blk.${l}.`;
      return {
        attn_norm: vec(p + 'attn_norm.weight'),
        attn_qkv: mat(p + 'attn_qkv.weight'),
        attn_q_norm: vec(p + 'attn_q_norm.weight'),
        attn_k_norm: vec(p + 'attn_k_norm.weight'),
        attn_output: mat(p + 'attn_output.weight'),
        post_attention_norm: vec(p + 'post_attention_norm'),
        ffn_norm: vec(p + 'ffn_norm.weight'),
        ffn_up: mat(p + 'ffn_up.weight'),
        ffn_down: mat(p + 'ffn_down.weight'),
        post_ffw_norm: vec(p + 'post_ffw_norm'),
      };
    });
    const l0 = this.layers[0];
    if (l0.attn_qkv.N !== (this.nHead + 2) * D || l0.ffn_up.N !== 2 * this.nFf || l0.attn_output.K !== this.nHead * D)
      throw new Error('unexpected shapes');
    this.chunk = opts.chunk ?? 256;
    this.emulate = !!opts.emulateLlamaCpu;
    this.noWindow = !!opts.noWindow;
    this.pool = new Pool(opts.threads ?? Math.min(16, Math.max(0, cpus().length - 1)));
  }

  // Reads the GGUF header and every tensor's byte range into one SharedArrayBuffer (tensor
  // offsets relative to the data section).
  static async load(path: string, opts: LoadOptions = {}): Promise<RefModel> {
    const fd = openSync(path, 'r');
    try {
      const size = fstatSync(fd).size;
      let gguf: Gguf | undefined;
      for (let n = 8 << 20; !gguf; n *= 2) {
        const head = new Uint8Array(Math.min(n, size));
        readSync(fd, head, 0, head.length, 0);
        try {
          gguf = parseGguf(head);
        } catch (e) {
          if (!(e instanceof RangeError) || n >= size) throw e;
        }
      }
      const data = new Uint8Array(new SharedArrayBuffer(size - gguf.dataStart));
      for (const t of gguf.tensors) {
        for (let done = 0; done < t.bytes; ) {
          const len = Math.min(t.bytes - done, 1 << 30);
          done += readSync(fd, data, t.offset + done, len, gguf.dataStart + t.offset + done);
        }
      }
      return new RefModel(gguf, data, opts);
    } finally {
      closeSync(fd);
    }
  }

  newSequence(): Seq {
    return new Seq(this);
  }

  close() {
    this.pool.close();
  }

  // y[n][N] = W · x[n][K]
  matmul(m: Mat, x: Float32Array, n: number, y = shared(n * m.N)) {
    this.pool.run({ op: 'mat', type: m.type, w: m.w, K: m.K, N: m.N, x, y, n, q8: this.emulate });
    return y;
  }

  attention(job: Omit<Extract<Job, { op: 'attn' }>, 'op'>) {
    this.pool.run({ op: 'attn', ...job });
  }

  embed(tokens: number[], x: Float32Array) {
    const e = this.tokEmbd, d = this.dModel;
    const row = new Float64Array(d);
    tokens.forEach((tok, t) => {
      if (!(tok >= 0 && tok < this.nVocab)) throw new Error(`bad token ${tok}`);
      // embedding rows are rows of token_embd ([1536, vocab])
      this.matRow(e, tok, row);
      for (let i = 0; i < d; i++) x[t * d + i] = row[i];
    });
  }

  private matRow(m: Mat, r: number, out: Float64Array) {
    if (m.type === 'F32') {
      const f = new Float32Array(m.w.buffer, m.w.byteOffset + r * m.K * 4, m.K);
      for (let i = 0; i < m.K; i++) out[i] = f[i];
    } else dequantRow(m.type, m.w, r, m.K, out);
  }
}

export class Seq implements RefSeq {
  pos = 0;
  private cap = 0;
  private kc: Float32Array[] = [];
  private vc: Float32Array[] = [];
  constructor(private m: RefModel) {}

  private reserve(n: number) {
    if (n <= this.cap) return;
    const cap = Math.max(n, this.cap * 2, 256);
    const grow = (a: Float32Array | undefined) => {
      const b = shared(cap * D);
      if (a) b.set(a.subarray(0, this.pos * D));
      return b;
    };
    for (let l = 0; l < this.m.nLayer; l++) {
      this.kc[l] = grow(this.kc[l]);
      this.vc[l] = grow(this.vc[l]);
    }
    this.cap = cap;
  }

  forward(tokens: number[], capture?: Capture): Float32Array {
    if (!tokens.length) throw new Error('no tokens');
    let last: Float32Array | undefined;
    for (let i = 0; i < tokens.length; i += this.m.chunk) {
      const part = tokens.slice(i, i + this.m.chunk);
      last = this.chunk(part, capture);
    }
    return this.logits(last!, capture);
  }

  // Runs n tokens through all layers; returns the final residual stream of the last token.
  //
  // Capture names (per token, llama.cpp graph names where it has one):
  //   inp_embd, then per layer l: attn_norm-l, qkv-l [2304], attn_q_norm-l [2048] (normed, before
  //   rope), attn_k_norm-l [128], q_rope-l [2048], k_rope-l [128], v-l [128], kqv_out-l [2048]
  //   (attention before attn_output), attn_out-l [1536], attn_post_norm-l, attn_residual-l,
  //   ffn_norm-l, ffn_up-l [12288], ffn_swiglu-l [6144], ffn_out-l, ffn_post_norm-l, l_out-l;
  //   then (last token only) result_norm [1536], result_output [vocab].
  private chunk(tokens: number[], capture?: Capture): Float32Array {
    const m = this.m, n = tokens.length, d = m.dModel;
    const x = new Float32Array(n * d);
    m.embed(tokens, x);
    if (capture) for (let t = 0; t < n; t++) capture('inp_embd', x.slice(t * d, (t + 1) * d), this.pos + t);
    this.runLayers(x, n, 0, m.nLayer, capture);
    return x.slice((n - 1) * d);
  }

  // Runs layers [l0, l1) on the residual stream x ([n][d_model], updated in place) of n tokens at
  // the next n positions, and advances the position. forward() runs all layers; tests also run
  // single layers on llama.cpp's input to that layer (then only layers l0..l1-1 have KV entries).
  runLayers(x: Float32Array, n: number, l0: number, l1: number, capture?: Capture) {
    const m = this.m, d = m.dModel, H = m.nHead, qw = H * D, F = m.nFf;
    const pos0 = this.pos, eps = m.eps;
    this.reserve(pos0 + n);
    const cap = (name: string, a: Float32Array, w: number) => {
      if (capture) for (let t = 0; t < n; t++) capture(name, a.slice(t * w, (t + 1) * w), pos0 + t);
    };
    const h = shared(n * d), a = shared(n * qw), q = shared(n * qw), g = shared(n * F);
    const cos = new Float64Array(D / 2), sin = new Float64Array(D / 2);

    for (let l = l0; l < l1; l++) {
      const L = m.layers[l], s = `-${l}`;
      // attention block
      for (let t = 0; t < n; t++) rmsnorm(x, t * d, d, L.attn_norm, eps, h, t * d);
      cap('attn_norm' + s, h, d);
      const qkv = m.matmul(L.attn_qkv, h, n);
      cap('qkv' + s, qkv, qw + 2 * D);
      const kc = this.kc[l], vc = this.vc[l];
      for (let t = 0; t < n; t++) {
        const o = t * (qw + 2 * D), p = pos0 + t;
        for (let hd = 0; hd < H; hd++) rmsnorm(qkv, o + hd * D, D, L.attn_q_norm, eps, q, t * qw + hd * D);
        rmsnorm(qkv, o + qw, D, L.attn_k_norm, eps, kc, p * D);
        vc.set(qkv.subarray(o + qw + D, o + qw + 2 * D), p * D);
      }
      cap('attn_q_norm' + s, q, qw);
      if (capture) for (let t = 0; t < n; t++) capture('attn_k_norm' + s, kc.slice((pos0 + t) * D, (pos0 + t + 1) * D), pos0 + t);
      for (let t = 0; t < n; t++) {
        ropeCosSin(m.ropes[l], pos0 + t, cos, sin);
        for (let hd = 0; hd < H; hd++) rope(q, t * qw + hd * D, cos, sin);
        rope(kc, (pos0 + t) * D, cos, sin);
      }
      if (m.emulate) {
        for (let i = 0; i < n * qw; i++) q[i] = Math.f16round(q[i]);
        for (let i = pos0 * D; i < (pos0 + n) * D; i++) (kc[i] = Math.f16round(kc[i])), (vc[i] = Math.f16round(vc[i]));
      }
      cap('q_rope' + s, q, qw);
      if (capture)
        for (let t = 0; t < n; t++) {
          const p = pos0 + t;
          capture('k_rope' + s, kc.slice(p * D, (p + 1) * D), p);
          capture('v' + s, vc.slice(p * D, (p + 1) * D), p);
        }
      m.attention({ q, k: kc, v: vc, o: a, n, pos0, heads: H, window: m.isSwa[l] && !m.noWindow ? m.window : Infinity, scale: 1 / Math.sqrt(D) });
      cap('kqv_out' + s, a, qw);
      const ao = m.matmul(L.attn_output, a, n);
      cap('attn_out' + s, ao, d);
      for (let t = 0; t < n; t++) rmsnorm(ao, t * d, d, L.post_attention_norm, eps, ao, t * d);
      cap('attn_post_norm' + s, ao, d);
      for (let i = 0; i < n * d; i++) x[i] += ao[i];
      cap('attn_residual' + s, x, d);

      // feed-forward block
      for (let t = 0; t < n; t++) rmsnorm(x, t * d, d, L.ffn_norm, eps, h, t * d);
      cap('ffn_norm' + s, h, d);
      const u = m.matmul(L.ffn_up, h, n);
      cap('ffn_up' + s, u, 2 * F);
      for (let t = 0; t < n; t++)
        for (let i = 0; i < F; i++) {
          const gate = u[t * 2 * F + i], up = u[t * 2 * F + F + i];
          g[t * F + i] = (gate / (1 + Math.exp(-gate))) * up; // silu(first half) * second half
        }
      cap('ffn_swiglu' + s, g, F);
      const f = m.matmul(L.ffn_down, g, n);
      cap('ffn_out' + s, f, d);
      for (let t = 0; t < n; t++) rmsnorm(f, t * d, d, L.post_ffw_norm, eps, f, t * d);
      cap('ffn_post_norm' + s, f, d);
      for (let i = 0; i < n * d; i++) x[i] += f[i];
      cap('l_out' + s, x, d);
    }
    this.pos += n;
  }

  private logits(xLast: Float32Array, capture?: Capture): Float32Array {
    const m = this.m, d = m.dModel;
    const hn = shared(d);
    rmsnorm(xLast, 0, d, m.outputNorm, m.eps, hn, 0);
    capture?.('result_norm', hn.slice(), this.pos - 1);
    const out = m.matmul(m.output, hn, 1);
    capture?.('result_output', out.slice(), this.pos - 1);
    return out.slice();
  }
}
