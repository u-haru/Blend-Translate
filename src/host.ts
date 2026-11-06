// Model host: downloads/caches the GGUF once, runs PLaMo 3 Translate with the project's own
// WebGPU engine (engine/: WGSL kernels, no llama.cpp) and answers the content scripts' and the
// popup's messages (tr / status / reset). It lives in the offscreen document in Chrome and in the
// background page in Firefox; importing this module installs the message listener, startHost()
// begins loading the model.
import { Engine } from '../engine/engine';

const MODEL_URL =
  'https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/plamo-3-translate-0.8b-Q4_K_M.gguf';

type Req = { text: string; tgt: string; ctx?: string };
type Job = Req & { tab?: number; done: (out: string | null) => void };

const T = (tag: string) => `<|plamo:tag|>${tag}`;
const clean = (s: string) => s.replaceAll('<|plamo:', '<| plamo:');

// PFML3 prompt, same as the model's chat_template (BOS is added by the tokenizer).
function prompt({ text, tgt, ctx }: Req) {
  let p = `${T('dataset')}<|plamo:msg|>translation`;
  if (ctx) p += `${T('context')}<|plamo:msg|>${clean(ctx)}`;
  return p + `${T('input')}<|plamo:msg|>${clean(text)}${T('output')}<|plamo:key|>lang<|plamo:val|>${tgt}<|plamo:msg|>`;
}

// Sequences decoded together in one step (each matmul reads its weights once for all of them).
const SLOTS = 16;

// Shown in the popup.
export type Status = {
  phase: 'download' | 'load' | 'ready' | 'error';
  pct?: number; // download progress
  err?: string;
  gpu?: boolean;
  why?: string; // why not the GPU
  queued: number;
  running: number;
  tps: number; // generated tokens/s while busy
};
let status: Omit<Status, 'queued' | 'running' | 'tps'> = { phase: 'load' };
let tokens = 0, busyMs = 0, busySince = 0;
let engine: Engine | null = null;
let failed = false;
let queue: Job[] = [];
let running = 0;

// Feeds the engine at most SLOTS jobs; the rest wait here so the newest (whatever just scrolled
// into view) goes first and a tab's pending work can be dropped.
function pump() {
  if (failed) return queue.splice(0).forEach((j) => j.done(null));
  while (engine && running < SLOTS && queue.length) {
    const job = queue.pop()!;
    if (!running++) busySince = performance.now();
    run(engine, job).finally(() => {
      if (!--running) busyMs += performance.now() - busySince;
      pump();
    });
  }
}

async function run(e: Engine, job: Job) {
  let out: string | null = null;
  try {
    const res = await e.complete(prompt(job), Math.min(1024, job.text.length * 3 + 32));
    out = res.text.trim();
    tokens += res.tokens;
  } catch (err) {
    console.error(err);
  }
  job.done(out);
}

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  const tab = sender.tab?.id;
  if (msg.type === 'status') {
    if (!started) return false; // not loading yet (Firefox background page before the first init)
    const busy = busyMs + (running ? performance.now() - busySince : 0);
    return reply({ ...status, queued: queue.length, running, tps: busy ? (tokens / busy) * 1000 : 0 }), false;
  }
  if (msg.type === 'reset') {
    // drop only the calling tab's pending work (its settings changed)
    queue = queue.filter((j) => (j.tab === tab ? j.done(null) : true));
    return false;
  }
  if (msg.type !== 'tr') return;
  startHost();
  queue.push({ ...msg, tab, done: reply });
  pump();
  return true;
});

// Shader pipelines are compiled the first time a batch shape needs them; run batches of 8, 3 and
// 1 sequences once while loading so the first page doesn't pay for it.
async function warmUp(e: Engine) {
  for (const n of [SLOTS, 3, 1]) {
    await Promise.all(Array.from({ length: n }, (_, i) => e.complete(prompt({ text: `warm up ${i}`, tgt: 'ja' }), 3)));
  }
}

// Stream the GGUF into OPFS once; the .part file is renamed only when complete.
async function download(): Promise<File> {
  const dir = await navigator.storage.getDirectory();
  const name = MODEL_URL.split('/').pop()!;
  const cached = await dir.getFileHandle(name).then((h) => h.getFile(), () => null);
  if (cached) return cached;
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`download failed: ${res.status}`);
  const total = +res.headers.get('content-length')! || 0;
  const part = await dir.getFileHandle(name + '.part', { create: true });
  let got = 0;
  const count = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, c) {
      got += chunk.length;
      status = { phase: 'download', pct: total ? Math.floor((got / total) * 100) : undefined };
      c.enqueue(chunk);
    },
  });
  await res.body!.pipeThrough(count).pipeTo(await part.createWritable());
  await (part as any).move(name);
  return part.getFile();
}

let started = false;

// Starts downloading/loading the model (once).
export function startHost() {
  if (started) return;
  started = true;
  void load();
}

async function load() {
  try {
    const model = await download();
    status = { phase: 'load' };
    const gpuApi = (navigator as any).gpu;
    const adapter = await gpuApi?.requestAdapter().catch(() => null);
    if (!adapter) {
      status = { phase: 'error', gpu: false, why: !gpuApi ? 'WebGPU が無効' : 'GPU アダプタを取得できない', err: 'WebGPU が使えません' };
      failed = true;
    } else {
      const e = await Engine.create(model, { slots: SLOTS });
      await warmUp(e);
      engine = e;
      status = { phase: 'ready', gpu: true };
    }
    pump();
  } catch (e) {
    status = { phase: 'error', err: String(e) };
    failed = true;
    pump();
  }
}
