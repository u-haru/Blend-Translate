// Page-translation benchmark: the paragraphs below mixed at a level (src/blend mixText) with the real
// prompts, all paragraphs at once as a page does, through one engine. Reports generated tokens/s
// over the busy time (what the popup shows) and all tokens computed (prompt + generated).
//   ?level=1..5 (default 3)  ?rep=2 (timings of the last)  ?tgt=ja  ?tune=0  ?path=…  ?gemm=N
import { Engine } from '../engine';
import type { Path } from '../kernels/matvec';
import { mixText } from '../../src/blend';
import { prompt } from '../../src/prompt';

const q = new URLSearchParams(location.search);
const log = (s: string) => (document.getElementById('log')!.textContent += `\n${s}`);

const PAGE = [
  'The city council voted on Tuesday to expand the bike lane network across the downtown area, adding twelve kilometres of protected lanes over the next three years.',
  'Supporters argued that safer streets would encourage more residents to cycle to work, while several shop owners worried that removing parking spaces would hurt their business.',
  'A study published last spring found that neighbourhoods with protected lanes saw a steady rise in foot traffic, and most local stores reported higher sales after the first year.',
  'Engineers plan to start with the busiest corridors, where traffic data shows the highest number of collisions between cars and bicycles.',
  'The project will be funded partly by a national grant for low-carbon transport, with the rest coming from the city budget that was approved in December.',
  'Construction is expected to begin in early summer, and the council has promised to hold public meetings in each district before the final routes are fixed.',
  'Critics say the timeline is too ambitious, pointing out that a similar plan announced five years ago was delayed several times and eventually cut in half.',
  'Still, the mayor said the city could no longer afford to wait, noting that transport accounts for nearly a third of its greenhouse gas emissions.',
  'Residents who want to share their views can fill out an online survey, which will remain open until the end of next month.',
  'The results of the survey, together with updated traffic counts, will be presented to the council in a report this autumn.',
];

async function main() {
  const device = await Engine.requestDevice();
  const file = await (await fetch('/model.gguf')).blob();
  const opts: any = { device, slots: 16, path: (q.get('path') ?? undefined) as Path | undefined, tuning: q.get('tune') === '0' ? false : undefined };
  if (q.has('gemm')) opts.gemm = +q.get('gemm')!;
  if (q.has('gemm16')) opts.gemm16 = q.get('gemm16') === '1';
  if (q.has('gemmTn')) opts.gemmTn = +q.get('gemmTn')!;
  const engine = await Engine.create(file, opts);
  log(`path=${engine.path} gemm=${(engine as any).gemmMin ?? '-'} tuning=${JSON.stringify(engine.tuning)}`);
  // warm-up as the host does (pipelines compiled before timing)
  for (const n of [16, 3, 1]) await Promise.all(Array.from({ length: n }, (_, i) => engine.complete(prompt({ text: `warm up ${i}`, tgt: 'ja' }), 3)));

  const level = +(q.get('level') ?? 3), tgt = q.get('tgt') ?? 'ja';
  let gen = 0, promptToks = 0, reqs = 0, busy = 0, running = 0, since = 0;
  const tr = async (text: string, to: string, ctx?: string) => {
    if (running++ === 0) since = performance.now();
    const p = prompt({ text, tgt: to as any, ctx });
    promptToks += engine.tokenizer.encode(p, { addBos: true }).length;
    reqs++;
    const r = await engine.complete(p, Math.min(1024, text.length * 3 + 32));
    gen += r.tokens;
    if (--running === 0) busy += performance.now() - since;
    return r.text.trim();
  };
  const rep = +(q.get('rep') ?? 2);
  let res: any = null;
  for (let r = 0; r < rep; r++) {
    gen = promptToks = reqs = busy = 0;
    const s0 = { ...engine.stats } as any;
    const t = performance.now();
    // a different page each time (only the fixed prompt head can come from the previous one)
    const lead = ['Today, ', 'Meanwhile, ', 'In fact, ', 'According to reports, ', 'Last week, '][r % 5];
    await Promise.all(PAGE.map((p) => lead + p[0].toLowerCase() + p.slice(1)).map((p) => mixText(tr as any, p, 'en', tgt as any, level, () => {})));
    const ms = performance.now() - t;
    const st = engine.stats as any;
    res = {
      level, reqs, ms: Math.round(ms), busyMs: Math.round(busy), generated: gen, prompt: promptToks,
      genPerSec: +((gen / busy) * 1000).toFixed(0), allPerSec: +(((st.tokens - s0.tokens) / busy) * 1000).toFixed(0),
      steps: st.steps - s0.steps, msPerStep: +(busy / (st.steps - s0.steps)).toFixed(2),
      reused: st.reused === undefined ? null : st.reused - s0.reused,
      path: engine.path, gemm: (engine as any).gemmMin, gemmTn: engine.tuning?.gemmTn, gemm16: engine.tuning?.gemm16, gemmLog: engine.tuning?.gemmLog,
    };
    log(JSON.stringify(res));
  }
  (window as any).__result = res;
}
main().catch((e) => {
  log(`ERROR ${e?.stack ?? e}`);
  (window as any).__result = { error: String(e?.stack ?? e) };
});
