// Model host: downloads/caches the GGUF once and runs PLaMo 3 Translate with the project's own
// WebGPU engine (engine/: WGSL kernels, no llama.cpp). In the extension it lives in the offscreen
// document in Chrome and in the background page in Firefox, behind host-messages.ts; the web
// page (web.ts) runs it in the page itself. startHost() begins loading the model.
import { Engine } from '../engine/engine';
import type { Tuning } from '../engine/kernels/matvec';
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
  err?: string; // 'webgpu' | 'verify' | 'network' (shown localized by the popup/page) or an exception's text
  why?: 'noApi' | 'noAdapter'; // why WebGPU is unavailable
  detail?: string; // what failed, for err 'network'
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

// A translation, or null if the request is malformed, over a limit, dropped or failed. `tab` groups
// requests so a tab's waiting work can be dropped (dropTab).
export function translate(text: unknown, tgt: unknown, ctx: unknown, tab: number): Promise<string | null> {
  if (typeof text !== 'string' || (ctx != null && typeof ctx !== 'string') || !validLang(tgt) ||
      text.length + (ctx?.length ?? 0) > MAX_TEXT)
    return Promise.resolve(null);
  startHost();
  // over a limit: drop the oldest waiting jobs (this tab's first); the newest are what's on screen
  const mine = queue.filter((j) => j.tab === tab);
  if (mine.length >= MAX_PER_TAB) drop(mine[0]);
  else if (queue.length >= MAX_QUEUED) drop(queue[0]);
  return new Promise((done) => {
    queue.push({ text, ctx: ctx ?? undefined, tgt, tab, done });
    pump();
  });
}

// null until loading has started (the popup shows nothing before)
export function hostStatus(): Status | null {
  if (!started) return null;
  const busy = busyMs + (running ? performance.now() - busySince : 0);
  return { ...status, queued: queue.length, running, tps: busy ? (tokens / busy) * 1000 : 0 };
}

function drop(job: Job) {
  queue = queue.filter((j) => j !== job);
  job.done(null);
}
// Drops a tab's waiting jobs for these requests (JSON [tgt, text, ctx], as content.ts keys them):
// their paragraph scrolled out of view. Running ones finish.
export function cancelJobs(tab: number, keys: unknown) {
  if (!Array.isArray(keys)) return;
  const set = new Set(keys);
  queue = queue.filter((j) => (j.tab === tab && set.has(JSON.stringify([j.tgt, j.text, j.ctx ?? null])) ? j.done(null) : true));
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

// The engine measures its matmul kernels on this GPU the first time (a few seconds; the built-in
// choices were tuned on an RTX 5090 and can be far off elsewhere, e.g. on Apple GPUs). The result
// is kept per GPU and browser version; bump the first element when the matmul kernel changes.
const TUNING_KEY = 'matvec-tuning';
const tuningId = (a: GPUAdapter) => JSON.stringify([7, a.info.vendor, a.info.architecture, a.info.device, a.info.description, navigator.userAgent]);
function savedTuning(id: string): Tuning | undefined {
  try {
    const c = JSON.parse(localStorage.getItem(TUNING_KEY) ?? 'null');
    return c?.id === id && c.tuning?.pick ? c.tuning : undefined;
  } catch {
    return undefined;
  }
}
function saveTuning(id: string, tuning: Tuning | null) {
  try {
    if (tuning) localStorage.setItem(TUNING_KEY, JSON.stringify({ id, tuning }));
  } catch {}
}

// Whether the model is already downloaded (the web page asks before it downloads 573 MB).
export async function isCached() {
  const dir = await navigator.storage.getDirectory();
  const f = await dir.getFileHandle(CACHE).then((h) => h.getFile(), () => null);
  return f?.size === MODEL.size;
}

class VerifyError extends Error {}
class NetworkError extends Error {}

// Stream the GGUF into OPFS once, hashing it on the way; the .part file becomes the cache only
// when its size and SHA-256 match. An interrupted download resumes where it stopped (HTTP Range;
// the bytes already there are hashed first). Other files (older revisions) are removed.
async function download(): Promise<File> {
  const dir = await navigator.storage.getDirectory();
  for await (const name of (dir as any).keys() as AsyncIterable<string>)
    if (name !== CACHE && name !== CACHE + '.part') await dir.removeEntry(name).catch(() => {});
  const cached = await dir.getFileHandle(CACHE).then((h) => h.getFile(), () => null);
  if (cached?.size === MODEL.size) return cached;
  if (cached) await dir.removeEntry(CACHE);

  const part = await dir.getFileHandle(CACHE + '.part', { create: true });
  const hash = new Sha256();
  let got = (await part.getFile()).size;
  if (got >= MODEL.size) got = 0; // can't be a resumable prefix
  for (let at = 0, old = await part.getFile(); at < got; at += 16 << 20) {
    hash.update(new Uint8Array(await old.slice(at, Math.min(got, at + (16 << 20))).arrayBuffer()));
    status = { phase: 'download', pct: Math.floor((at / MODEL.size) * 100) };
  }

  // a connection that stops sending counts as failed (fetch alone would wait forever)
  const abort = new AbortController();
  let stall = 0;
  const alive = () => (clearTimeout(stall), (stall = setTimeout(() => abort.abort(), 30_000) as unknown as number));
  alive();
  try {
    const res = await fetch(MODEL.url, { signal: abort.signal, headers: got ? { Range: `bytes=${got}-` } : {} }).catch((e) => {
      throw new NetworkError(String(e));
    });
    if (res.status === 200 && got) (got = 0), hash.reset(); // server ignored the range: start over
    else if (!res.ok) throw new NetworkError(`HTTP ${res.status}`);
    const out = await part.createWritable({ keepExistingData: got > 0 });
    await out.truncate(got);
    await out.seek(got);
    const check = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, c) {
        alive();
        got += chunk.length;
        if (got > MODEL.size) throw new VerifyError();
        hash.update(chunk);
        status = { phase: 'download', pct: Math.floor((got / MODEL.size) * 100) };
        c.enqueue(chunk);
      },
    });
    // Written data is kept when the transfer breaks (close, not abort), so a retry resumes.
    await res.body!.pipeThrough(check).pipeTo(out, { preventAbort: true }).catch(async (e) => {
      await out.close().catch(() => {});
      throw e instanceof VerifyError ? e : new NetworkError(String(e));
    });
  } finally {
    clearTimeout(stall);
  }
  if (got !== MODEL.size || hash.hex() !== MODEL.sha256) {
    await dir.removeEntry(CACHE + '.part').catch(() => {});
    throw new VerifyError();
  }
  await (part as any).move(CACHE);
  return part.getFile();
}

// Loading runs once at a time. After a failure, the next translation request tries again, but not
// sooner than a backoff (5 s, doubling up to 5 min) so a broken network isn't hammered; the popup's
// retry button tries again at once.
let started = false; // ever (the popup shows nothing before)
let loading = false;
let failures = 0, failedAt = 0;

export function startHost(now = false) {
  if (engine || loading) return;
  if (failed && !now && Date.now() - failedAt < Math.min(300_000, 5000 * 2 ** (failures - 1))) return;
  started = loading = true;
  failed = false;
  status = { phase: 'load' };
  void load().finally(() => (loading = false));
}

async function load() {
  try {
    const model = await download();
    status = { phase: 'load' };
    const gpuApi = (navigator as any).gpu;
    const adapter = await gpuApi?.requestAdapter().catch(() => null);
    if (!adapter) throw Object.assign(new Error('webgpu'), { why: !gpuApi ? 'noApi' : 'noAdapter' });
    const id = tuningId(adapter);
    const e = await Engine.create(model, { slots: SLOTS, tuning: savedTuning(id) });
    saveTuning(id, e.tuning);
    await warmUp(e);
    engine = e;
    status = { phase: 'ready' };
    failures = 0;
  } catch (e: any) {
    console.error(e);
    status =
      e?.why ? { phase: 'error', why: e.why, err: 'webgpu' }
      : e instanceof NetworkError ? { phase: 'error', err: 'network', detail: e.message }
      : { phase: 'error', err: e instanceof VerifyError ? 'verify' : String(e) };
    failed = true;
    failures++;
    failedAt = Date.now();
  }
  pump();
}
