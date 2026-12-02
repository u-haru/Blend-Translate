// PLaMo 3 Translate on WebGPU: greedy generation for up to `slots` sequences at once.
//
// A submit runs the newest token of every generating sequence plus prompt tokens of new ones through
// all 16 layers, the output layer for the rows that need logits and argmax on the GPU, then keeps
// those sequences generating for a few more steps, each step's argmax feeding the next. Submits are
// pipelined (see loop()): the next one takes its tokens from the previous one's argmax on the GPU,
// so neither the readback latency (mapAsync: ~3ms Chrome, ~100ms Firefox) nor new requests make
// the GPU wait.
import { AddRmsNorm } from './kernels/add_rms_norm';
import { Argmax } from './kernels/argmax';
import { Attention } from './kernels/attention';
import { Uniforms } from './kernels/common';
import { GetRowsQ4K } from './kernels/get_rows_q4k';
import { Gemm } from './kernels/matmul';
import { MatVec, type Path, type Tuning, type Weight } from './kernels/matvec';
import { Readback } from './kernels/readback';
import { RmsNorm } from './kernels/rms_norm';
import { QkRopeKv } from './kernels/qk_rope_kv';
import { ROPE_FULL, ROPE_WINDOW } from './kernels/rope_neox';
import { SwiGlu } from './kernels/swiglu';
import { HP, isFull, Model } from './model';
import { Tokenizer } from './tokenizer';

export type EngineOptions = {
  slots?: number; // sequences decoded together (default 8)
  ctx?: number; // max positions per sequence (default 4096)
  maxBatch?: number; // tokens per step (default 64)
  // How matmuls read their input (see Path in kernels/matvec.ts). Default: dp4a where the WGSL
  // feature exists, else f32, unless tuning finds another path clearly faster on this device.
  path?: Path;
  dp4a?: boolean; // older spelling: true = path 'dp4a', false = 'f32'
  // Matmul kernel choices for this device: a previous run's `engine.tuning` (callers cache it),
  // false for the built-in rule, or undefined to measure them now (MatVec.tune, a few seconds).
  tuning?: Tuning | false;
  // Matmuls over this many token rows or more use the tiled GEMM (kernels/matmul.ts), 0 never.
  // Default: as tuned (Gemm.tune), or never without tuning.
  gemm?: number;
  gemm16?: boolean; // the GEMM's f16-math variant (default: as tuned; needs shader-f16)
  gemmTn?: 32 | 64; // columns per GEMM tile (default: as tuned)
  // Steps per submit: after the first step (prompt and/or decode tokens), every sequence that got
  // logits keeps generating on the GPU, each step's argmax feeding the next step's embedding
  // lookup. Default 4, or 16 where reading results back is slow (Firefox: ~100ms per readback).
  chain?: number;
  // Submits kept in flight while every sequence is generating, so the GPU never waits for a
  // readback (default 2, or 3 where readbacks are slow; deeper only adds steps computed past a
  // sequence's end).
  depth?: number;
  device?: GPUDevice;
  onProgress?: (frac: number) => void; // weight upload
};

type Pending = {
  prompt: number[]; // token ids incl. BOS
  out: number[]; // generated ids, as results arrive
  maxTokens: number;
  done: boolean; // finished (EOS or maxTokens); tokens computed after that are dropped
  resolve: (ids: number[]) => void;
  reject: (e: unknown) => void;
};

// One token row of a submit's first step. Its token comes from the CPU (prompt) or, for a
// generating sequence, from the previous submit's argmax: bids[from].
type StepRow = { seq: Pending; slot: number; pos: number; token: number; from: number | null; logits: boolean };

// Where a sequence stands on the GPU, i.e. counting submits still in flight.
type Cursor = { seq: Pending; pos: number; from: number | null; produced: number };

const KV_ROW = HP.headDim * 2; // bytes per cache row (one f16 key or value head)

const f32 = (device: GPUDevice, label: string, floats: number) =>
  device.createBuffer({ label, size: Math.max(16, floats * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

export class Engine {
  readonly slots: number;
  readonly ctx: number;
  readonly maxBatch: number;
  readonly path: Path;
  get dp4a() {
    return this.path === 'dp4a';
  }
  readonly chain: number;
  readonly depth: number;
  readonly readbackMs: number; // measured latency of one readback
  readonly tuning: Tuning | null; // matmul kernel choices (null: the built-in rule)
  readonly tokenizer: Tokenizer;
  readonly window: number; // ring rows of window layers: 2048 + maxBatch (a chunk must not overwrite keys it still reads)
  stats = { steps: 0, tokens: 0, generated: 0, reused: 0, copied: 0, encodeMs: 0, waitMs: 0, byN: new Map<number, { steps: number; encodeMs: number; waitMs: number }>() };

  private active: (Pending | null)[];
  // Prompt prefixes whose keys and values sit in each slot's cache (rows 0..written), from its
  // latest request: a new prompt that starts the same way (every prompt shares a fixed head, a
  // sentence's phrases share the sentence as context) reuses them instead of computing them again.
  private hist: ({ tokens: number[]; cur: Cursor } | null)[];
  private copies: { from: number; to: number; rows: number }[] = []; // cache rows to copy before the next submit
  private bcopy: GPUBuffer; // copies go through it (a buffer can't be copied into itself)
  private queue: Pending[] = [];
  private running = false;

  // kernels
  private mv: MatVec;
  private norm: RmsNorm;
  private addNorm: AddRmsNorm;
  private qkr: QkRopeKv;
  private swiglu: SwiGlu;
  private embed: GetRowsQ4K;
  private argmax: Argmax;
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
  private gemm: Gemm | null;
  readonly gemmMin: number; // matmuls over this many rows or more use the GEMM (0: never)
  private bscratch: GPUBuffer | null; // matmul input converted for the path (f16 / q8_1)
  // The matmul inputs bh, bhl, batt and bg hold f16 (the kernels writing them do it directly) when
  // the path reads f16 and the device has shader-f16; then there is no pack pass before a matmul.
  readonly f16Acts: boolean;
  private kv: { k: GPUBuffer; v: GPUBuffer; rows: number; ring: number; window: number }[];

  private constructor(
    private device: GPUDevice,
    private model: Model,
    private readbacks: Readback[], // one per submit in flight
    o: Required<Omit<EngineOptions, 'device' | 'onProgress' | 'tuning' | 'dp4a' | 'gemm' | 'gemm16' | 'gemmTn'>> & { readbackMs: number; tuning: Tuning | null; sgMin: number; sgMax: number; f16Acts: boolean; gemm?: number; gemm16?: boolean; gemmTn?: 32 | 64 },
  ) {
    this.tuning = o.tuning;
    this.slots = o.slots;
    this.ctx = o.ctx;
    this.maxBatch = o.maxBatch;
    this.path = o.path;
    this.chain = o.chain;
    this.depth = o.depth;
    this.readbackMs = o.readbackMs;
    this.window = HP.window + o.maxBatch;
    this.tokenizer = Tokenizer.fromGguf(model.gguf.meta);
    this.active = Array(o.slots).fill(null);
    this.hist = Array(o.slots).fill(null);
    const B = o.maxBatch;
    // uniform slots: every encode in a submit takes one, and a chained submit holds `chain` steps.
    // Matvec: per matrix, groups of 8 rows × (a q8 quantize + one encode per weight chunk). Step 0
    // has up to maxBatch rows (prompt tokens), the chained steps up to `slots` rows; the output
    // matrix runs on the rows that need logits (<= slots) in every step.
    const C = o.chain;
    const groups = (rows: number) => Math.min(2, Math.ceil(rows / 8)); // groups of 8 + the rest
    const layerChunks = Math.max(...model.layers.flatMap((l) => [l.qkv, l.attnOut, l.up, l.down].map((w) => w.chunks.length)));
    const perLayerGroup = 4 * (1 + layerChunks); // 4 matrices per layer
    const mvSlots =
      HP.layers * perLayerGroup * (groups(B) + (C - 1) * groups(o.slots)) + C * groups(o.slots) * (1 + model.output.chunks.length);
    this.f16Acts = o.f16Acts;
    this.mv = new MatVec(device, o.path, mvSlots + 64, o.tuning, o.sgMin, o.f16Acts);
    this.gemmMin = o.gemm ?? o.tuning?.gemm ?? 0;
    const math16 = !!(o.gemm16 ?? o.tuning?.gemm16) && device.features.has('shader-f16');
    const tn = o.gemmTn ?? o.tuning?.gemmTn ?? 32;
    this.gemm = this.gemmMin ? new Gemm(device, o.f16Acts, C * (HP.layers * 4 * layerChunks + model.output.chunks.length) + 64, { tn, math16 }) : null;
    // row sums by subgroups: they must fit in the 32-thread rows (128-value heads) and, as the tuner
    // checked, be made of consecutive invocations
    const normSg = !!o.tuning?.sg && o.sgMin >= 4 && o.sgMax > 0 && o.sgMax <= 32;
    this.norm = new RmsNorm(device, Math.max(256, C * 40), normSg);
    this.addNorm = new AddRmsNorm(device, Math.max(256, C * 40), normSg);
    this.qkr = new QkRopeKv(device, Math.max(64, C * 20));
    this.swiglu = new SwiGlu(device, Math.max(64, C * 20));
    this.embed = new GetRowsQ4K(device, Math.max(8, C * 2));
    this.argmax = new Argmax(device, Math.max(8, C * 4));
    this.attn = new Attention(device, {
      partialCapacity: Math.max(1024, B * 16),
      uniformSlots: Math.max(64, C * 20),
      half: device.features.has('shader-f16'),
      // the tuner checked that a row's lanes share a subgroup (o.tuning.sg)
      subgroups: !!o.tuning?.sg && o.sgMin >= 16,
      outF16: o.f16Acts,
    });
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
    const scratch = MatVec.scratchBytes(o.path, HP.ffn, B); // the widest input is ffn_down's 6144
    this.bscratch = scratch ? device.createBuffer({ label: 'matmul input', size: scratch, usage: GPUBufferUsage.STORAGE }) : null;
    this.bcopy = device.createBuffer({ label: 'cache copy', size: HP.window * KV_ROW, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.kv = Array.from({ length: HP.layers }, (_, l) => {
      const rows = isFull(l) ? o.ctx : this.window;
      const bytes = o.slots * rows * HP.headDim * 2;
      const buf = (kind: string) => device.createBuffer({ label: `${kind}cache ${l}`, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      return { k: buf('k'), v: buf('v'), rows, ring: rows, window: isFull(l) ? 0 : HP.window };
    });
  }

  static async create(file: Blob, opts: EngineOptions = {}): Promise<Engine> {
    const device = opts.device ?? (await Engine.requestDevice());
    Uniforms.deferred = true; // kernel parameters are uploaded once per submit (see common.ts)
    const model = await Model.load(device, file, opts.onProgress);
    const slots = opts.slots ?? 8;
    // capacity: the ids of the longest chain for every slot
    const cap = Math.max(64, 32 * slots);
    // Firefox hands results back on a ~100ms tick: there, make each tick carry more steps
    const probe = new Readback(device, cap);
    const readbackMs = await Engine.measureReadback(device, probe);
    const slow = readbackMs > 20;
    const chain = opts.chain ?? (slow ? 16 : 4);
    const depth = opts.depth ?? (slow ? 3 : 2);
    const readbacks = [probe, ...Array.from({ length: depth - 1 }, () => new Readback(device, cap))];
    // the paths this device can run, the default first
    const paths: Path[] = navigator.gpu.wgslLanguageFeatures.has('packed_4x8_integer_dot_product') ? ['dp4a', 'f32', 'f16'] : ['f32', 'f16'];
    const hasF16 = device.features.has('shader-f16');
    if (hasF16) paths.push('half');
    // subgroup kernels need the feature and the smallest subgroup size the device may use
    const sgMin = device.features.has('subgroups') ? ((device as any).adapterInfo?.subgroupMinSize ?? 0) : 0;
    const sgMax = device.features.has('subgroups') ? ((device as any).adapterInfo?.subgroupMaxSize ?? 0) : 0;
    const forced = opts.path ?? (opts.dp4a === undefined ? undefined : opts.dp4a ? 'dp4a' : 'f32');
    if (forced && !paths.includes(forced)) throw new Error(`matmul path ${forced} is not available on this device`);
    // a saved tuning only counts if its path still runs here (and is the forced one, if any)
    let tuning = opts.tuning && paths.includes(opts.tuning.path) && (!forced || opts.tuning.path === forced) ? opts.tuning : null;
    // Tuning times kernels by wall clock; where results take ~100ms to come back (Firefox) the
    // timings mean nothing and tuning takes minutes, so the defaults are used there.
    if (opts.tuning !== false && !tuning && readbackMs < 30) {
      // every matrix, in forward-pass order
      const weights = [...model.layers.flatMap((l) => [l.qkv, l.attnOut, l.up, l.down]), model.output];
      tuning = await MatVec.tune(device, weights, forced ? [forced] : paths, sgMin, hasF16);
    }
    const path = forced ?? tuning?.path ?? paths[0];
    const f16Acts = hasF16 && (path === 'f16' || path === 'half');
    if (tuning && tuning.gemm === undefined) {
      const weights = [...model.layers.flatMap((l) => [l.qkv, l.attnOut, l.up, l.down])];
      const g = await Gemm.tune(device, weights, path, tuning, sgMin, f16Acts);
      tuning = { ...tuning, gemm: g.min, gemmTn: g.variant.tn, gemm16: g.variant.math16, gemmLog: g.log };
    }
    return new Engine(device, model, readbacks, { slots, ctx: opts.ctx ?? 4096, maxBatch: opts.maxBatch ?? 64, path, chain, depth, readbackMs, tuning, sgMin, sgMax, f16Acts, gemm: opts.gemm, gemm16: opts.gemm16, gemmTn: opts.gemmTn });
  }

  // Median time from submit to values for a trivial readback (Chrome ~3ms, Firefox ~100ms).
  private static async measureReadback(device: GPUDevice, rb: Readback): Promise<number> {
    const src = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const times: number[] = [];
    for (let i = 0; i < 5; i++) {
      const enc = device.createCommandEncoder();
      rb.copy(enc, src, 0, 1);
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await rb.read();
      times.push(performance.now() - t);
    }
    src.destroy();
    return times.sort((a, b) => a - b)[2];
  }

  // Default limits are enough (phones); ask for more binding size where the adapter has it so the
  // 135 MB output matrix is bound in one piece, and for shader-f16 / subgroups where they exist.
  static async requestDevice(): Promise<GPUDevice> {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter not available');
    // f16 math and subgroups are optional: the matmul tuner tries them where they exist
    const requiredFeatures = (['shader-f16', 'subgroups'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
    return adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30),
      },
    });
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
      this.queue.push({ prompt, out: [], maxTokens, done: false, resolve, reject });
      if (!this.running) void this.loop();
    });
  }

  // Continuous generation with up to `depth` submits in flight. A submit's first step mixes the
  // generating sequences (their next token is the previous submit's argmax, copied on the GPU) with
  // prompt tokens of new sequences, which join as soon as a slot is free — nothing waits for the
  // submits in flight. The sequences that get logits then generate chain-1 more steps on the GPU.
  // Results are applied in submit order; a sequence's end is only known when its results arrive,
  // so it may be computed a little further, and those tokens are dropped.
  private async loop() {
    this.running = true;
    const cur: (Cursor | null)[] = Array(this.slots).fill(null);
    type Flight = { rows: StepRow[]; logit: StepRow[]; chain: number; ids: Promise<number[]> };
    const flights: Flight[] = [];
    let rbNext = 0;
    const take = (q: Pending, id: number) => {
      if (q.done) return;
      if (this.tokenizer.isEog(id)) q.done = true;
      else if (q.out.push(id) >= q.maxTokens) q.done = true;
    };
    try {
      for (;;) {
        while (this.queue.length && this.active.includes(null)) this.assign(this.queue.shift()!, cur);
        const rows = flights.length < this.depth ? this.plan(cur) : [];
        if (rows.length) {
          const logit = rows.filter((r) => r.logits);
          const m = logit.length;
          const fit = Math.floor(this.readbacks[0].capacity / Math.max(1, m));
          const room = m ? Math.min(...logit.map((r) => Math.min(r.seq.maxTokens - cur[r.slot]!.produced, this.ctx - r.pos))) : 1;
          const chain = m ? Math.max(1, Math.min(this.chain, fit, room)) : 1;
          const ids = this.launch(rows, chain, rbNext++ % this.readbacks.length);
          flights.push({ rows, logit, chain, ids });
          // advance the cursors past what this submit computes
          for (const r of rows) if (!r.logits) cur[r.slot]!.pos = r.pos + 1;
          logit.forEach((r, i) => Object.assign(cur[r.slot]!, { pos: r.pos + chain, from: (chain - 1) * m + i, produced: cur[r.slot]!.produced + chain }));
          continue;
        }
        if (!flights.length) break; // nothing to compute and nothing in flight
        const fl = flights.shift()!;
        const ids = await fl.ids;
        for (let k = 0; k < fl.chain; k++) fl.logit.forEach((r, i) => take(r.seq, ids[k * fl.logit.length + i]));
        for (let s = 0; s < this.slots; s++) {
          const q = this.active[s];
          if (q?.done) {
            q.resolve(q.out);
            this.active[s] = cur[s] = null;
          }
        }
      }
    } catch (e) {
      for (const p of [...this.active, ...this.queue]) p?.reject(e);
      this.active.fill(null);
      this.queue = [];
    } finally {
      this.running = false;
    }
  }

  // Starts q in a free slot, skipping the prompt prefix some slot's cache already holds: in place if
  // the free slot has it, else copied there (copies run at the start of the next submit, after the
  // submits that wrote them). Rows count only while the slot's sequence stayed under the window
  // layers' ring (past it, later positions overwrite early rows), and the last prompt token is always
  // computed, for its logits.
  private assign(q: Pending, cur: (Cursor | null)[]) {
    const valid = (s: number) => {
      const h = this.hist[s];
      if (!h || h.cur.pos > this.window) return 0;
      const n = Math.min(h.cur.pos, h.tokens.length, q.prompt.length - 1, HP.window);
      let i = 0;
      while (i < n && h.tokens[i] === q.prompt[i]) i++;
      return i;
    };
    const lcp = this.hist.map((_, s) => valid(s));
    const free = [...lcp.keys()].filter((s) => !this.active[s]);
    const src = lcp.indexOf(Math.max(...lcp));
    // in place if a free slot has the longest prefix; else the free slot whose prefix is shortest
    const slot = free.find((s) => lcp[s] === lcp[src]) ?? free.reduce((a, s) => (lcp[s] < lcp[a] ? s : a));
    let start = lcp[slot];
    if (lcp[src] > start && lcp[src] >= 4) {
      this.copies.push({ from: src, to: slot, rows: lcp[src] });
      this.stats.copied += lcp[src];
      start = lcp[src];
    }
    const c: Cursor = { seq: q, pos: start, from: null, produced: 0 };
    this.active[slot] = q;
    cur[slot] = c;
    this.hist[slot] = { tokens: q.prompt, cur: c };
    this.stats.reused += start;
  }

  // The first step of the next submit: every generating sequence's next token, then prompt tokens
  // (up to maxBatch rows in all, in slot order; a prompt's last token gets logits).
  private plan(cur: (Cursor | null)[]): StepRow[] {
    const rows: StepRow[] = [];
    cur.forEach((c, slot) => {
      if (c && c.from !== null && !c.seq.done && c.produced < c.seq.maxTokens && c.pos < this.ctx)
        rows.push({ seq: c.seq, slot, pos: c.pos, token: 0, from: c.from, logits: true });
    });
    cur.forEach((c, slot) => {
      if (!c || c.from !== null) return;
      const n = Math.min(c.seq.prompt.length - c.pos, this.maxBatch - rows.length);
      for (let i = 0; i < n; i++) {
        const pos = c.pos + i;
        rows.push({ seq: c.seq, slot, pos, token: c.seq.prompt[pos], from: null, logits: pos === c.seq.prompt.length - 1 });
      }
    });
    return rows;
  }

  // Encodes and submits `chain` steps: step 0 over `rows` (each token from the CPU or copied from the
  // previous submit's argmax), then chain-1 steps over the rows that need logits, each taking the
  // previous step's argmax. Resolves to the argmax ids, [chain][logit rows].
  private async launch(rows: StepRow[], chain: number, rbIndex: number): Promise<number[]> {
    const d = this.device, n = rows.length, B = this.maxBatch, D = HP.dModel;
    const t0 = performance.now();
    const need = rows.map((r, i) => (r.logits ? i : -1)).filter((i) => i >= 0);
    const m = need.length;
    d.queue.writeBuffer(this.btok, 0, new Uint32Array(rows.map((r) => r.token)));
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
    this.gemm?.reset();
    for (const k of [this.mv, this.norm, this.addNorm, this.qkr, this.swiglu, this.embed, this.argmax, this.attn]) k.reset();
    const maxPos = Math.max(...rows.map((r) => r.pos));

    const enc = d.createCommandEncoder();
    // prompt prefixes copied from other slots (see assign)
    for (const c of this.copies)
      for (const kv of this.kv)
        for (const b of [kv.k, kv.v]) {
          enc.copyBufferToBuffer(b, c.from * kv.rows * KV_ROW, this.bcopy, 0, c.rows * KV_ROW);
          enc.copyBufferToBuffer(this.bcopy, 0, b, c.to * kv.rows * KV_ROW, c.rows * KV_ROW);
        }
    this.copies = [];
    // generating rows: their token is the previous submit's argmax, still on the GPU
    rows.forEach((r, i) => r.from !== null && enc.copyBufferToBuffer(this.bids, r.from * 4, this.btok, i * 4, 4));
    let pass = enc.beginComputePass();
    // step 0
    this.layers(pass, n, { buffer: this.btok }, 0, maxPos);
    if (m && m < n) {
      // only some rows need logits: gather their final-normed rows first
      pass.end();
      const e = this.f16Acts ? 2 : 4; // bytes per value
      need.forEach((ri, i) => enc.copyBufferToBuffer(this.bh, ri * D * e, this.bhl, i * D * e, D * e));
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
    pass.end();
    rb.copy(enc, this.bids, 0, count);
    Uniforms.flushAll(); // this submit's kernel parameters, one write per kernel wrapper
    d.queue.submit([enc.finish()]);
    const t1 = performance.now();
    // waits on mapAsync, so pending messages (new requests) get handled meanwhile
    const out = Array.from(await rb.read());
    const t2 = performance.now();
    this.stats.steps += chain;
    this.stats.tokens += n + (chain - 1) * m;
    this.stats.generated += count;
    this.stats.encodeMs += t1 - t0;
    this.stats.waitMs += t2 - t1;
    const key = chain > 1 ? 1000 + n : n; // 1000+n: a chained submit with n first-step rows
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
    this.norm.encode(pass, { x: { buffer: this.bx, tokenStride: D }, out: { buffer: this.bh, tokenStride: D, half: this.f16Acts }, w: { buffer: L[0].attnNorm }, n, dim: D });
    for (let l = 0; l < HP.layers; l++) {
      const ly = L[l], kv = this.kv[l];
      this.matmul(pass, ly.qkv, this.bh, D, n, this.bqkv);
      const cache = { kCache: kv.k, vCache: kv.v, ring: kv.ring, rows: kv.rows };
      // q_norm / k_norm, RoPE, and k / v into the cache
      this.qkr.encode(pass, { n, qkv: this.bqkv, stride: HP.qkv, meta: this.bmeta, metaOffset: at * 2, qNorm: ly.qNorm, kNorm: ly.kNorm, eps: HP.eps, rope: isFull(l) ? ROPE_FULL : ROPE_WINDOW, ...cache });
      const maxKeys = kv.window ? Math.min(maxPos + 1, kv.window) : maxPos + 1;
      this.attn.encode(pass, { n, window: kv.window, qkv: this.bqkv, meta: this.bmeta, metaOffset: at * 2, out: this.batt, maxKeys, ...cache });
      this.matmul(pass, ly.attnOut, this.batt, HP.heads * HP.headDim, n, this.bo);
      this.addNorm.encode(pass, {
        x: { buffer: this.bx, stride: D },
        y: { buffer: this.bo, stride: D },
        w: { buffer: ly.postAttnNorm },
        n,
        dim: D,
        next: { w: { buffer: ly.ffnNorm }, out: { buffer: this.bh, stride: D, half: this.f16Acts } },
      });
      this.matmul(pass, ly.up, this.bh, D, n, this.bu);
      if (this.mv.fusesSwiglu && !(this.gemm && n >= this.gemmMin)) {
        // the matvec's input conversion computes silu(gate) * up itself
        this.mv.matmul(pass, ly.down, { buffer: this.bu, offset: 0, stride: 2 * HP.ffn, swiglu: true }, n, { buffer: this.bo, offset: 0 }, this.bscratch);
      } else {
        this.swiglu.encode(pass, { u: { buffer: this.bu }, g: { buffer: this.bg, half: this.f16Acts }, n, ff: HP.ffn });
        this.matmul(pass, ly.down, this.bg, HP.ffn, n, this.bo);
      }
      this.addNorm.encode(pass, {
        x: { buffer: this.bx, stride: D },
        y: { buffer: this.bo, stride: D },
        w: { buffer: ly.postFfnNorm },
        n,
        dim: D,
        // the next layer's attn_norm, or output_norm after the last layer
        next: { w: { buffer: l + 1 < HP.layers ? L[l + 1].attnNorm : this.model.outputNorm }, out: { buffer: this.bh, stride: D, half: this.f16Acts } },
      });
    }
  }

  // out[c][0..w.n) = W · in[c] for the n token rows of `input` (row stride k): by the GEMM from
  // gemmMin rows (prompts), else by the matvec (groups of 8 columns in one dispatch).
  private matmul(pass: GPUComputePassEncoder, w: Weight, input: GPUBuffer, k: number, n: number, out: GPUBuffer) {
    if (this.gemm && n >= this.gemmMin) return this.gemm.matmul(pass, w, { buffer: input, offset: 0, stride: k }, n, { buffer: out, offset: 0 });
    this.mv.matmul(pass, w, { buffer: input, offset: 0, stride: k }, n, { buffer: out, offset: 0 }, this.bscratch);
  }
}
