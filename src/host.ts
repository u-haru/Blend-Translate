// Model host: downloads/caches the GGUF once, runs PLaMo 3 Translate with the project's own
// WebGPU engine (engine/: WGSL kernels, no llama.cpp) and answers the content scripts' and the
// popup's messages (tr / status / reset). It lives in the offscreen document in Chrome and in the
// background page in Firefox; importing this module installs the message listener, startHost()
// begins loading the model.
import { Engine } from '../engine/engine';
import { prompt, validLang, type Req } from './prompt';
import { Sha256 } from './sha256';

// The model file, pinned to a revision (its weights and tokenizer are those the engine was verified
// against token-for-token with llama.cpp) and checked by size and SHA-256 before it is used.
const MODEL = {
  url: 'https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/dbeb0856cb0b004b484f190bb71dd65876297013/plamo-3-translate-0.8b-Q4_K_M.gguf',
  size: 573123200,
  sha256: '923b2f28a9856de1b8b3b610a7e59ded0b14d007466fd5dd526e6a9ecaadafdd',
};
// OPFS cache name: carries the hash, so a file from another revision is never mistaken for it.
const CACHE = `plamo-3-translate-0.8b-Q4_K_M.${MODEL.sha256.slice(0, 16)}.gguf`;

type Job = Req & { tab?: number; done: (out: string | null) => void };

// Request limits: a page can't make the host queue unbounded work.
const MAX_TEXT = 4000; // characters of text + context
const MAX_QUEUED = 2000; // all tabs
const MAX_PER_TAB = 500;

// Sequences decoded together in one step (each matmul reads its weights once for all of them).
const SLOTS = 16;

// Shown in the popup.
export type Status = {
  phase: 'download' | 'load' | 'ready' | 'error';
  pct?: number; // download progress
  err?: string; // 'webgpu' | 'verify' (shown localized by the popup/page) or an exception's text
  gpu?: boolean;
  why?: 'noApi' | 'noAdapter'; // why WebGPU is unavailable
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
  if (sender.id !== chrome.runtime.id) return;
  const tab = sender.tab?.id;
  if (msg.type === 'status') {
    if (!started) return false; // not loading yet (Firefox background page before the first init)
    const busy = busyMs + (running ? performance.now() - busySince : 0);
    return reply({ ...status, queued: queue.length, running, tps: busy ? (tokens / busy) * 1000 : 0 }), false;
  }
  if (msg.type === 'reset') return dropTab(tab), false; // the calling tab's settings changed
  if (msg.type === 'drop') return !sender.tab && dropTab(msg.tab), false; // tab closed (from the background)
  if (msg.type !== 'tr') return;
  const { text, ctx, tgt } = msg;
  if (tab === undefined || typeof text !== 'string' || (ctx != null && typeof ctx !== 'string') || !validLang(tgt) ||
      text.length + (ctx?.length ?? 0) > MAX_TEXT)
    return reply(null), false;
  startHost();
  // over a limit: drop the oldest waiting jobs (this tab's first); the newest are what's on screen
  const mine = queue.filter((j) => j.tab === tab);
  if (mine.length >= MAX_PER_TAB) drop(mine[0]);
  else if (queue.length >= MAX_QUEUED) drop(queue[0]);
  queue.push({ text, ctx, tgt, tab, done: reply });
  pump();
  return true;
});

function drop(job: Job) {
  queue = queue.filter((j) => j !== job);
  job.done(null);
}
// Drops a tab's waiting jobs (the up to SLOTS running ones finish).
export function dropTab(tab: number | undefined) {
  if (tab !== undefined) queue = queue.filter((j) => (j.tab === tab ? j.done(null) : true));
}

// Shader pipelines are compiled the first time a batch shape needs them; run batches of 8, 3 and
// 1 sequences once while loading so the first page doesn't pay for it.
async function warmUp(e: Engine) {
  for (const n of [SLOTS, 3, 1]) {
    await Promise.all(Array.from({ length: n }, (_, i) => e.complete(prompt({ text: `warm up ${i}`, tgt: 'ja' }), 3)));
  }
}

class VerifyError extends Error {}

// Stream the GGUF into OPFS once, hashing it on the way; the .part file becomes the cache only
// when its size and SHA-256 match. Other files (older revisions, failed downloads) are removed.
async function download(): Promise<File> {
  const dir = await navigator.storage.getDirectory();
  for await (const name of (dir as any).keys() as AsyncIterable<string>)
    if (name !== CACHE) await dir.removeEntry(name).catch(() => {});
  const cached = await dir.getFileHandle(CACHE).then((h) => h.getFile(), () => null);
  if (cached?.size === MODEL.size) return cached;
  if (cached) await dir.removeEntry(CACHE);
  const res = await fetch(MODEL.url);
  if (!res.ok) throw new Error(`download failed: ${res.status}`);
  const part = await dir.getFileHandle(CACHE + '.part', { create: true });
  const hash = new Sha256();
  let got = 0;
  const check = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, c) {
      got += chunk.length;
      if (got > MODEL.size) throw new VerifyError();
      hash.update(chunk);
      status = { phase: 'download', pct: Math.floor((got / MODEL.size) * 100) };
      c.enqueue(chunk);
    },
    flush() {
      if (got !== MODEL.size || hash.hex() !== MODEL.sha256) throw new VerifyError();
    },
  });
  try {
    await res.body!.pipeThrough(check).pipeTo(await part.createWritable());
  } catch (e) {
    await dir.removeEntry(CACHE + '.part').catch(() => {});
    throw e;
  }
  await (part as any).move(CACHE);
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
      status = { phase: 'error', gpu: false, why: !gpuApi ? 'noApi' : 'noAdapter', err: 'webgpu' };
      failed = true;
    } else {
      const e = await Engine.create(model, { slots: SLOTS });
      await warmUp(e);
      engine = e;
      status = { phase: 'ready', gpu: true };
    }
    pump();
  } catch (e) {
    status = { phase: 'error', err: e instanceof VerifyError ? 'verify' : String(e) };
    failed = true;
    pump();
  }
}
