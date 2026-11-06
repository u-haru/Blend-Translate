// PLaMo 3 Translate on WebGPU: greedy generation for up to `slots` sequences at once.
//
// Each step (one queue submit) runs the tokens chosen by scheduler.ts — the newest token of every
// generating sequence plus prompt tokens — through all 16 layers, then the output layer only for
// the rows that need logits, argmax on the GPU, and reads the chosen ids back through a canvas
// (kernels/readback.ts; ~0.7ms instead of ~3ms for mapAsync).
import { AddRmsNorm } from './kernels/add_rms_norm';
import { Argmax } from './kernels/argmax';
import { Attention, KvWrite } from './kernels/attention';
import { GetRowsQ4K } from './kernels/get_rows_q4k';
import { MatVec, type Weight } from './kernels/matvec';
import { Readback } from './kernels/readback';
import { RmsNorm } from './kernels/rms_norm';
import { ROPE_FULL, ROPE_WINDOW, RopeNeox } from './kernels/rope_neox';
import { SwiGlu } from './kernels/swiglu';
import { HP, isFull, Model } from './model';
import { applyStep, planStep, type Row, type Seq } from './scheduler';
import { Tokenizer } from './tokenizer';

export type EngineOptions = {
  slots?: number; // sequences decoded together (default 8)
  ctx?: number; // max positions per sequence (default 4096)
  maxBatch?: number; // tokens per step (default 64)
  dp4a?: boolean; // int8 matmul path (default: when the WGSL feature exists)
  // Steps per submit: after the first step (prompt and/or decode tokens), every sequence that got
  // logits keeps generating on the GPU, each step's argmax feeding the next step's embedding
  // lookup. Default 4, or 8 where reading results back is slow (Firefox: ~100ms per readback).
  chain?: number;
  // Submits kept in flight while every sequence is generating, so the GPU never waits for a
  // readback (default 2; deeper only adds steps computed past a sequence's end).
  depth?: number;
  // 'map' (default): mapAsync; 'canvas': the canvas readback trick (kernels/readback.ts).
  readback?: 'map' | 'canvas';
  device?: GPUDevice;
  onProgress?: (frac: number) => void; // weight upload
};

// A macrotask yield without setTimeout's clamping (~0.05ms instead of 1-4ms).
const channel = new MessageChannel();
const waiting: (() => void)[] = [];
channel.port1.onmessage = () => waiting.shift()?.();
const yieldTask = () => new Promise<void>((r) => (waiting.push(r), channel.port2.postMessage(0)));

type Pending = Seq & { resolve: (ids: number[]) => void; reject: (e: unknown) => void };

const f32 = (device: GPUDevice, label: string, floats: number) =>
  device.createBuffer({ label, size: Math.max(16, floats * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

export class Engine {
  readonly slots: number;
  readonly ctx: number;
  readonly maxBatch: number;
  readonly dp4a: boolean;
  readonly chain: number;
  readonly depth: number;
  readonly readbackMs: number; // measured latency of one readback
  readonly tokenizer: Tokenizer;
  readonly window: number; // ring rows of window layers: 2048 + maxBatch (a chunk must not overwrite keys it still reads)
  stats = { steps: 0, tokens: 0, generated: 0, encodeMs: 0, waitMs: 0, byN: new Map<number, { steps: number; encodeMs: number; waitMs: number }>() };

  private active: (Pending | null)[];
  private queue: Pending[] = [];
  private running = false;

  // kernels
  private mv: MatVec;
  private norm: RmsNorm;
  private addNorm: AddRmsNorm;
  private rope: RopeNeox;
  private swiglu: SwiGlu;
  private embed: GetRowsQ4K;
  private argmax: Argmax;
  private kvw: KvWrite;
  private attn: Attention;

  // activations, token-major, maxBatch rows
  private bx: GPUBuffer; // residual [B][1536]
  private bh: GPUBuffer; // normed [B][1536]
  private bqkv: GPUBuffer; // [B][2304]
  private batt: GPUBuffer; // [B][2048]
  private bo: GPUBuffer; // [B][1536]
  private bu: GPUBuffer; // [B][12288]
  private bg: GPUBuffer; // [B][6144]
  private bhl: GPUBuffer; // final-normed rows that need logits [slots][1536]
  private blogits: GPUBuffer; // [slots][107520]
  private bids: GPUBuffer; // u32 [chain][slots]: argmax of each chained step
  private btok: GPUBuffer; // u32 [B]
  private bpos: GPUBuffer; // u32 [chain][B]
  private bmeta: GPUBuffer; // u32 [chain][B][2] (slot, pos)
  private bq8: GPUBuffer | null;
  private kv: { k: GPUBuffer; v: GPUBuffer; rows: number; ring: number; window: number }[];

  private constructor(
    private device: GPUDevice,
    private model: Model,
    private readbacks: Readback[], // one per submit in flight
    o: Required<Omit<EngineOptions, 'device' | 'onProgress' | 'readback'>> & { readbackMs: number },
  ) {
    this.slots = o.slots;
    this.ctx = o.ctx;
    this.maxBatch = o.maxBatch;
    this.dp4a = o.dp4a;
    this.chain = o.chain;
    this.depth = o.depth;
    this.readbackMs = o.readbackMs;
    this.window = HP.window + o.maxBatch;
    this.tokenizer = Tokenizer.fromGguf(model.gguf.meta);
    this.active = Array(o.slots).fill(null);
    const B = o.maxBatch;
    // uniform slots: every encode in a submit takes one, and a chained submit holds `chain` steps
    const C = o.chain;
    this.mv = new MatVec(device, o.dp4a, Math.max(4096, C * (HP.layers * 4 * 2 * Math.ceil(o.slots / 8) + 8)));
    this.norm = new RmsNorm(device, Math.max(256, C * 40));
    this.addNorm = new AddRmsNorm(device, Math.max(256, C * 40));
    this.rope = new RopeNeox(device, Math.max(256, C * 20));
    this.swiglu = new SwiGlu(device, Math.max(64, C * 20));
    this.embed = new GetRowsQ4K(device, Math.max(8, C * 2));
    this.argmax = new Argmax(device, Math.max(8, C * 4));
    this.kvw = new KvWrite(device, Math.max(64, C * 20));
    this.attn = new Attention(device, { partialCapacity: Math.max(1024, B * 16), uniformSlots: Math.max(64, C * 20) });
    this.bx = f32(device, 'x', B * HP.dModel);
    this.bh = f32(device, 'h', B * HP.dModel);
    this.bqkv = f32(device, 'qkv', B * HP.qkv);
    this.batt = f32(device, 'att', B * HP.heads * HP.headDim);
    this.bo = f32(device, 'o', B * HP.dModel);
    this.bu = f32(device, 'u', B * 2 * HP.ffn);
    this.bg = f32(device, 'g', B * HP.ffn);
    this.bhl = f32(device, 'h logits', o.slots * HP.dModel);
    this.blogits = f32(device, 'logits', o.slots * HP.vocab);
    this.bids = f32(device, 'ids', C * o.slots);
    this.btok = f32(device, 'tokens', B);
    this.bpos = f32(device, 'pos', C * B);
    this.bmeta = f32(device, 'meta', C * B * 2);
    // q8_1 copy of one group of 8 input columns (the widest input is ffn_down's 6144)
    this.bq8 = o.dp4a ? device.createBuffer({ label: 'q8', size: MatVec.q8Bytes(HP.ffn, 8), usage: GPUBufferUsage.STORAGE }) : null;
    this.kv = Array.from({ length: HP.layers }, (_, l) => {
      const rows = isFull(l) ? o.ctx : this.window;
      const bytes = o.slots * rows * HP.headDim * 2;
      const buf = (kind: string) => device.createBuffer({ label: `${kind}cache ${l}`, size: bytes, usage: GPUBufferUsage.STORAGE });
      return { k: buf('k'), v: buf('v'), rows, ring: rows, window: isFull(l) ? 0 : HP.window };
    });
  }

  static async create(file: Blob, opts: EngineOptions = {}): Promise<Engine> {
    const device = opts.device ?? (await Engine.requestDevice());
    const model = await Model.load(device, file, opts.onProgress);
    const slots = opts.slots ?? 8;
    // capacity: the ids of the longest chain for every slot
    const cap = Math.max(64, 32 * slots);
    const first = await Readback.create(device, cap, opts.readback !== 'canvas');
    const readbackMs = await Engine.measureReadback(device, first);
    const slow = readbackMs > 20;
    const chain = opts.chain ?? (slow ? 8 : 4);
    // the canvas readback holds one frame, so it cannot have submits in flight
    const depth = first.sync ? 1 : (opts.depth ?? 2);
    const readbacks = [first];
    while (readbacks.length < depth) readbacks.push(await Readback.create(device, cap, true));
    const dp4a = opts.dp4a ?? navigator.gpu.wgslLanguageFeatures.has('packed_4x8_integer_dot_product');
    return new Engine(device, model, readbacks, { slots, ctx: opts.ctx ?? 4096, maxBatch: opts.maxBatch ?? 64, dp4a, chain, depth, readbackMs });
  }

  // Median time from submit to values for a trivial readback (Chrome ~3ms with mapAsync, ~0.7ms
  // with the canvas; Firefox ~100ms).
  private static async measureReadback(device: GPUDevice, rb: Readback): Promise<number> {
    const src = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE });
    const times: number[] = [];
    for (let i = 0; i < 5; i++) {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      rb.encode(pass, src, 0, 1);
      pass.end();
      rb.resolve(enc);
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      if (rb.sync) rb.read();
      else await rb.readAsync();
      times.push(performance.now() - t);
    }
    src.destroy();
    return times.sort((a, b) => a - b)[2];
  }

  // Default limits are enough (phones); ask for more binding size where the adapter has it so the
  // 135 MB output matrix is bound in one piece.
  static async requestDevice(): Promise<GPUDevice> {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter not available');
    return adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30),
      },
    });
  }

  get readbackMode() {
    return this.readbacks[0].mode;
  }

  // Greedy completion of a prompt (text with PFML special tokens; BOS is added).
  async complete(prompt: string, maxTokens: number): Promise<{ text: string; tokens: number }> {
    const ids = await this.generate(this.tokenizer.encode(prompt, { addBos: true }), maxTokens);
    return { text: this.tokenizer.decode(ids), tokens: ids.length };
  }

  generate(prompt: number[], maxTokens: number): Promise<number[]> {
    if (prompt.length + maxTokens > this.ctx) maxTokens = Math.max(1, this.ctx - prompt.length);
    if (prompt.length >= this.ctx) return Promise.reject(new Error(`prompt of ${prompt.length} tokens exceeds the ${this.ctx}-token context`));
    return new Promise((resolve, reject) => {
      this.queue.push({ prompt, out: [], fed: 0, maxTokens, resolve, reject });
      if (!this.running) void this.loop();
    });
  }

  private async loop() {
    this.running = true;
    try {
      for (;;) {
        for (let s = 0; s < this.slots && this.queue.length; s++) if (!this.active[s]) this.active[s] = this.queue.shift()!;
        const rows = planStep(this.active, this.maxBatch);
        if (!rows.length) break;
        await this.run(rows);
      }
    } catch (e) {
      for (const p of [...this.active, ...this.queue]) p?.reject(e);
      this.active.fill(null);
      this.queue = [];
    } finally {
      this.running = false;
    }
  }

  // Runs `rows` (one step) and, chained on the GPU, the sequences that get logits from it — then
  // keeps submitting further chains of those sequences without waiting for results while nothing
  // else needs scheduling (no prompt left to feed, no request waiting for a free slot). Results are
  // applied in submit order as they arrive; once a sequence finishes or a request waits, no new
  // submits are made and the ones in flight are drained (their tokens for finished sequences are
  // dropped).
  private async run(rows: Row[]) {
    const seqs = this.active;
    const gen = rows.filter((r) => r.logits); // sequences that continue on the GPU
    const ctxLeft = this.ctx - Math.max(...rows.map((r) => r.pos)) - 1;
    const left = gen.length ? Math.min(Math.max(...gen.map((r) => seqs[r.slot]!.maxTokens - seqs[r.slot]!.out.length)), ctxLeft) : 0;
    const waiting = () => this.queue.length > 0 && seqs.includes(null);
    // a prompt still unfinished after this step (in this batch or not in it at all) needs the CPU
    const promptLeft = seqs.some((q, slot) => q !== null && q.fed + rows.filter((r) => r.slot === slot && r.pos < q.prompt.length).length < q.prompt.length);
    const fit = Math.floor(this.readbacks[0].capacity / Math.max(1, gen.length));

    type Flight = { k0: number; chain: number; ids: Promise<number[]> };
    const flights: Flight[] = [];
    let issued = 0; // steps submitted after the first one
    const finished = new Set<number>();
    let stop = false;

    // first submit: rows, then up to chain-1 generation steps for `gen`
    const c0 = gen.length && !waiting() ? Math.max(1, Math.min(this.chain, left, fit)) : 1;
    flights.push({ k0: 0, chain: c0, ids: this.launch(rows, c0, null, 0) });
    issued = c0 - 1;
    let lastChain = c0; // steps in the latest submit: its last argmax is at bids[(lastChain - 1) * m]
    const canPipeline = () => gen.length > 0 && !promptLeft && !stop && !waiting() && issued < left - 1;
    let rbNext = 1; // readbacks rotate in submit order; at most depth submits are in flight
    const issue = () => {
      const chain = Math.min(this.chain, left - 1 - issued, fit);
      const k0 = issued + 1;
      const contRows = gen.map((r) => ({ ...r, pos: r.pos + k0, logits: true }));
      flights.push({ k0, chain, ids: this.launch(contRows, chain, (lastChain - 1) * gen.length, rbNext++ % this.readbacks.length) });
      lastChain = chain;
      issued += chain;
    };
    while (flights.length < this.depth && canPipeline()) issue();

    while (flights.length) {
      const f = flights.shift()!;
      const ids = await f.ids;
      for (let k = 0; k < f.chain; k++) {
        if (f.k0 + k === 0) {
          // the first step: prompt and decode rows as planned
          const done = applyStep(seqs, rows, ids.slice(0, gen.length), (id) => this.tokenizer.isEog(id));
          for (const s of done) finished.add(s);
          continue;
        }
        const live = gen.flatMap((r, i) => (finished.has(r.slot) ? [] : [{ r: { ...r, pos: r.pos + f.k0 + k, logits: true }, id: ids[k * gen.length + i] }]));
        if (!live.length) break;
        const done = applyStep(seqs, live.map((x) => x.r), live.map((x) => x.id), (id) => this.tokenizer.isEog(id));
        for (const s of done) finished.add(s);
      }
      if (finished.size) stop = true;
      if (flights.length < this.depth && canPipeline()) issue();
    }
    for (const s of finished) {
      seqs[s]!.resolve(seqs[s]!.out);
      seqs[s] = null;
    }
  }

  // Encodes and submits `chain` steps: step 0 over `rows` (tokens from the CPU, or, with `from`, the
  // argmax of the previous submit at bids[from..]), then chain-1 steps over the rows that need
  // logits, each taking the previous step's argmax. Resolves to the argmax ids, [chain][logit rows].
  private async launch(rows: Row[], chain: number, from: number | null, rbIndex: number): Promise<number[]> {
    const d = this.device, n = rows.length, B = this.maxBatch, D = HP.dModel;
    const t0 = performance.now();
    const need = rows.map((r, i) => (r.logits ? i : -1)).filter((i) => i >= 0);
    const m = need.length;
    if (from === null) d.queue.writeBuffer(this.btok, 0, new Uint32Array(rows.map((r) => r.token)));
    // positions / metadata: step 0 = rows, step k >= 1 = the logit rows at pos + k
    const pos = new Uint32Array(chain * B), meta = new Uint32Array(chain * B * 2);
    const put = (k: number, i: number, slot: number, p: number) => {
      pos[k * B + i] = p;
      meta[(k * B + i) * 2] = slot;
      meta[(k * B + i) * 2 + 1] = p;
    };
    rows.forEach((r, i) => put(0, i, r.slot, r.pos));
    for (let k = 1; k < chain; k++) need.forEach((ri, i) => put(k, i, rows[ri].slot, rows[ri].pos + k));
    d.queue.writeBuffer(this.bpos, 0, pos);
    d.queue.writeBuffer(this.bmeta, 0, meta);
    for (const k of [this.mv, this.norm, this.addNorm, this.rope, this.swiglu, this.embed, this.argmax, this.kvw, this.attn]) k.reset();
    const maxPos = Math.max(...rows.map((r) => r.pos));

    const enc = d.createCommandEncoder();
    let pass = enc.beginComputePass();
    // step 0
    this.layers(pass, n, from === null ? { buffer: this.btok } : { buffer: this.bids, offset: from }, 0, maxPos);
    if (m && m < n) {
      // only some rows need logits: gather their final-normed rows first
      pass.end();
      need.forEach((ri, i) => enc.copyBufferToBuffer(this.bh, ri * D * 4, this.bhl, i * D * 4, D * 4));
      pass = enc.beginComputePass();
    }
    if (m) {
      this.matmul(pass, this.model.output, m < n ? this.bhl : this.bh, D, m, this.blogits);
      this.argmax.encode(pass, { x: { buffer: this.blogits }, rows: m, n: HP.vocab, out: { buffer: this.bids } });
    }
    // steps 1..chain-1: the logit rows keep generating
    for (let k = 1; k < chain; k++) {
      this.layers(pass, m, { buffer: this.bids, offset: (k - 1) * m }, k * B, maxPos + k);
      this.matmul(pass, this.model.output, this.bh, D, m, this.blogits);
      this.argmax.encode(pass, { x: { buffer: this.blogits }, rows: m, n: HP.vocab, out: { buffer: this.bids, offset: k * m } });
    }
    const rb = this.readbacks[rbIndex];
    const count = chain * m;
    if (count) rb.encode(pass, this.bids, 0, count);
    pass.end();
    rb.resolve(enc);
    d.queue.submit([enc.finish()]);
    const t1 = performance.now();
    // Let pending messages run while the GPU works (the canvas read is synchronous; without a real
    // yield new requests could not join until every sequence finished).
    await yieldTask();
    const out = count ? Array.from(rb.sync ? rb.read() : await rb.readAsync()) : [];
    const t2 = performance.now();
    this.stats.steps += chain;
    this.stats.tokens += n + (chain - 1) * m;
    this.stats.generated += count;
    this.stats.encodeMs += t1 - t0;
    this.stats.waitMs += t2 - t1;
    const key = from !== null ? -chain : chain > 1 ? 1000 + n : n; // -chain: pipelined, 1000+n: first submit with a chain
    const st = this.stats.byN.get(key) ?? { steps: 0, encodeMs: 0, waitMs: 0 };
    st.steps++, (st.encodeMs += t1 - t0), (st.waitMs += t2 - t1);
    this.stats.byN.set(key, st);
    return out;
  }

  // Embedding lookup and the 16 layers for n token rows; leaves the final-normed rows in bh.
  // Positions and (slot, pos) metadata are read from row `at` of bpos / bmeta.
  private layers(pass: GPUComputePassEncoder, n: number, ids: { buffer: GPUBuffer; offset?: number }, at: number, maxPos: number) {
    const D = HP.dModel;
    const L = this.model.layers;
    this.embed.encode(pass, { table: { buffer: this.model.tokEmbd, rows: HP.vocab, k: D }, ids, out: { buffer: this.bx }, n });
    this.norm.encode(pass, { x: { buffer: this.bx, tokenStride: D }, out: { buffer: this.bh, tokenStride: D }, w: { buffer: L[0].attnNorm }, n, dim: D });
    for (let l = 0; l < HP.layers; l++) {
      const ly = L[l], kv = this.kv[l];
      this.matmul(pass, ly.qkv, this.bh, D, n, this.bqkv);
      this.norm.encode(pass, { x: { buffer: this.bqkv, tokenStride: HP.qkv, headStride: HP.headDim }, w: { buffer: ly.qNorm }, n, heads: HP.heads, dim: HP.headDim });
      this.norm.encode(pass, { x: { buffer: this.bqkv, offset: HP.heads * HP.headDim, tokenStride: HP.qkv }, w: { buffer: ly.kNorm }, n, dim: HP.headDim });
      this.rope.encode(pass, { x: { buffer: this.bqkv, tokenStride: HP.qkv }, heads: HP.heads + 1, n, pos: { buffer: this.bpos, offset: at }, params: isFull(l) ? ROPE_FULL : ROPE_WINDOW });
      const cache = { kCache: kv.k, vCache: kv.v, ring: kv.ring, rows: kv.rows };
      this.kvw.encode(pass, { n, src: this.bqkv, meta: this.bmeta, metaOffset: at * 2, ...cache });
      const maxKeys = kv.window ? Math.min(maxPos + 1, kv.window) : maxPos + 1;
      this.attn.encode(pass, { n, window: kv.window, qkv: this.bqkv, meta: this.bmeta, metaOffset: at * 2, out: this.batt, maxKeys, ...cache });
      this.matmul(pass, ly.attnOut, this.batt, HP.heads * HP.headDim, n, this.bo);
      this.addNorm.encode(pass, {
        x: { buffer: this.bx, stride: D },
        y: { buffer: this.bo, stride: D },
        w: { buffer: ly.postAttnNorm },
        n,
        dim: D,
        next: { w: { buffer: ly.ffnNorm }, out: { buffer: this.bh, stride: D } },
      });
      this.matmul(pass, ly.up, this.bh, D, n, this.bu);
      this.swiglu.encode(pass, { u: { buffer: this.bu }, g: { buffer: this.bg }, n, ff: HP.ffn });
      this.matmul(pass, ly.down, this.bg, HP.ffn, n, this.bo);
      this.addNorm.encode(pass, {
        x: { buffer: this.bx, stride: D },
        y: { buffer: this.bo, stride: D },
        w: { buffer: ly.postFfnNorm },
        n,
        dim: D,
        // the next layer's attn_norm, or output_norm after the last layer
        next: { w: { buffer: l + 1 < HP.layers ? L[l + 1].attnNorm : this.model.outputNorm }, out: { buffer: this.bh, stride: D } },
      });
    }
  }

  // out[c][0..w.n) = W · in[c] for the n token rows of `input` (row stride k), 8 columns at a time.
  private matmul(pass: GPUComputePassEncoder, w: Weight, input: GPUBuffer, k: number, n: number, out: GPUBuffer) {
    for (let c0 = 0; c0 < n; c0 += 8) {
      const cols = Math.min(8, n - c0);
      if (this.bq8) {
        this.mv.encodeQuantize(pass, { buffer: input, offset: c0 * k, stride: k }, k, cols, this.bq8);
        this.mv.encode(pass, w, { q8: this.bq8, offset: 0 }, cols, { buffer: out, offset: c0 * w.n });
      } else {
        this.mv.encode(pass, w, { buffer: input, offset: c0 * k, stride: k }, cols, { buffer: out, offset: c0 * w.n });
      }
    }
  }
}
