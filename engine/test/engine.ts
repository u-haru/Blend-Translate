// End-to-end engine test: greedy generation for the prompts native llama.cpp generated from
// (.native/ref/gen.jsonl, written by engine/test/ref.test.ts), compared token by token.
//   ?mobile=1     default WebGPU limits, no optional features
//   ?fallback=1   software adapter (SwiftShader)
//   ?path=f32|f16|half|dp4a   force the matmul path (?dp4a=0|1: f32 / dp4a)
//   ?tune=0       skip measuring the matmul kernels (use the built-in rule)
//   ?gemm=N       matmuls over N+ token rows use the tiled GEMM (0: never; default: as tuned)
//   ?gemm16=0|1   the GEMM's f16-math variant; ?gemmTn=32|64 its columns per tile (default: as tuned)
//   ?mode=parallel|sequential   all prompts at once (default) or one after another
//   ?slots=8&maxBatch=64&rep=1 (repeat the whole set; timings use the last repetition)
import { Engine } from '../engine';
import type { Path } from '../kernels/matvec';

type Ref = { ids: number[]; gen: { id: number; top: [number, number][] }[] };
const q = new URLSearchParams(location.search);
const log = (s: string) => (document.getElementById('log')!.textContent += `\n${s}`);

async function main() {
  const adapter = await navigator.gpu.requestAdapter(q.get('fallback') === '1' ? { forceFallbackAdapter: true } : {});
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = q.get('mobile') === '1' || q.get('fallback') === '1' ? await adapter.requestDevice() : await Engine.requestDevice();
  let gpuError = '';
  device.addEventListener('uncapturederror', (e) => (gpuError ||= (e as GPUUncapturedErrorEvent).error.message));

  const t0 = performance.now();
  const file = await (await fetch('/model.gguf')).blob();
  const tFetch = performance.now() - t0;
  const dp4a = q.has('dp4a') ? q.get('dp4a') === '1' : undefined;
  const path = (q.get('path') ?? undefined) as Path | undefined;
  const engine = await Engine.create(file, { device, dp4a, path, tuning: q.get('tune') === '0' ? false : undefined, gemm: q.has('gemm') ? +q.get('gemm')! : undefined, gemm16: q.has('gemm16') ? q.get('gemm16') === '1' : undefined, gemmTn: q.has('gemmTn') ? (+q.get('gemmTn')! as 32 | 64) : undefined, slots: +(q.get('slots') ?? 8), maxBatch: +(q.get('maxBatch') ?? 64), chain: q.has('chain') ? +q.get('chain')! : undefined, depth: q.has('depth') ? +q.get('depth')! : undefined });
  const tLoad = performance.now() - t0 - tFetch;
  log(`model fetched in ${tFetch.toFixed(0)} ms, engine ready in ${tLoad.toFixed(0)} ms; chain=${engine.chain} path=${engine.path} gemm=${engine.gemmMin} readback=${engine.readbackMs.toFixed(1)}ms adapter=${adapter.info.vendor} ${adapter.info.architecture}`);

  const refs: Ref[] = (await (await fetch('/native/ref/gen.jsonl')).text())
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l))
    .slice(0, +(q.get('n') ?? 99));
  const rep = +(q.get('rep') ?? 1);
  let outs: number[][] = [];
  let ms = 0, steps = 0;
  for (let r = 0; r < rep; r++) {
    engine.stats.byN.clear(); // per-step stats of the last repetition only
    const before = engine.stats.steps;
    const t = performance.now();
    if (q.get('mode') === 'sequential') {
      outs = [];
      for (const ref of refs) outs.push(await engine.generate(ref.ids, ref.gen.length + 4));
    } else outs = await Promise.all(refs.map((ref) => engine.generate(ref.ids, ref.gen.length + 4)));
    ms = performance.now() - t;
    steps = engine.stats.steps - before;
  }

  // compare with native: exact up to the first divergence; a divergence is acceptable only where
  // native's top-2 logits are within 0.1 (llama.cpp itself is that noisy, see SPEC)
  const cases = refs.map((ref, i) => {
    const want = ref.gen.map((g) => g.id).filter((id) => !engine.tokenizer.isEog(id));
    const got = outs[i];
    let k = 0;
    while (k < want.length && got[k] === want[k]) k++;
    const same = k === want.length && got.length === want.length;
    const margin = k < ref.gen.length ? ref.gen[k].top[0][1] - ref.gen[k].top[1][1] : 0;
    return {
      prompt: i,
      promptTokens: ref.ids.length,
      native: want.length,
      ours: got.length,
      matchedPrefix: k,
      same,
      divergeMargin: same ? null : +margin.toFixed(4),
      ok: same || margin < 0.1,
      text: engine.tokenizer.decode(got),
      nativeText: engine.tokenizer.decode(want),
    };
  });
  for (const c of cases) log(`#${c.prompt} ${c.same ? 'SAME' : `diverges at ${c.matchedPrefix} (native margin ${c.divergeMargin})`} ${c.ok ? 'OK' : 'NG'}\n  ours:   ${c.text}\n  native: ${c.nativeText}`);
  const generated = outs.reduce((a, o) => a + o.length, 0);
  const timing = { ms: +ms.toFixed(0), steps, msPerStep: +(ms / steps).toFixed(2), generated, tokPerSec: +((generated / ms) * 1000).toFixed(1) };
  log(`${q.get('mode') ?? 'parallel'}: ${JSON.stringify(timing)}${gpuError ? ` GPU ERROR ${gpuError}` : ''}`);
  const byN = Object.fromEntries([...engine.stats.byN].sort((a, b) => a[0] - b[0]).map(([n, b]) => [n, { steps: b.steps, encodeMs: +(b.encodeMs / b.steps).toFixed(2), waitMs: +(b.waitMs / b.steps).toFixed(2) }]));
  log(`prompt tokens reused: ${engine.stats.reused} (${engine.stats.copied} copied from another slot)`);
  (window as any).__result = { reused: engine.stats.reused, copied: engine.stats.copied, tuning: engine.tuning, chain: engine.chain, depth: engine.depth, readbackMs: engine.readbackMs, byN, ok: cases.every((c) => c.ok) && !gpuError, gpuError, path: engine.path, tLoad, timing, cases };
}

main().catch((e) => {
  log(`ERROR ${e?.stack ?? e}`);
  (window as any).__result = { ok: false, error: String(e?.stack ?? e) };
});
