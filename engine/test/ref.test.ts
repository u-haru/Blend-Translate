// bun engine/test/ref.test.ts [--native] [--quick]
//
// Checks the CPU reference (engine/ref/forward.ts) against native llama.cpp (.native/ref-dump, see
// engine/SPEC.md "Native reference"). Native outputs are cached under .native/ref/ (regenerated
// with --native or when missing; needs Docker). --quick skips the >2048-token prompt.
//
// 0. single ops (matmuls, norms, SwiGLU) on llama.cpp's own inputs: equal up to float rounding.
// 1. acts, isolated layers: for each layer l, llama.cpp's own input to that layer (l_out-(l-1)) is
//    run through our layer l with llama.cpp's roundings emulated (q8_K matmul inputs, f16 q/k/v);
//    relative L2 errors of its outputs must be small (this verifies each layer's math alone).
// 2. acts, end to end: our exact forward pass vs llama.cpp, per tensor of the last prompt token.
// 3. gen: greedy decoding, teacher-forced with llama.cpp's tokens; every step whose argmax differs
//    is listed with llama.cpp's top-1/top-2 margin (allowed only if < 0.1).
// 4. long prompt (> 2048 tokens): last-token attention outputs with and without the sliding window
//    (the window must matter for layers l % 8 < 7 and not for 7, 15), plus gen.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { RefModel } from '../ref/forward';

const root = fileURLToPath(new URL('../..', import.meta.url));
const dir = `${root}/.native/ref`;
const args = process.argv.slice(2);
const quick = args.includes('--quick');

// ---- prompts (PFML as built by src/offscreen.ts prompt()) ----
const T = (t: string) => `<|plamo:tag|>${t}`;
const P = (text: string, tgt: string, ctx?: string) => {
  let p = `${T('dataset')}<|plamo:msg|>translation`;
  if (ctx) p += `${T('context')}<|plamo:msg|>${ctx}`;
  return p + `${T('input')}<|plamo:msg|>${text}${T('output')}<|plamo:key|>lang<|plamo:val|>${tgt}<|plamo:msg|>`;
};
const prompts = [
  P('The quick brown fox jumps over the lazy dog.', 'ja'),
  P('WebGPU is a new web standard that exposes modern GPU capabilities, allowing high-performance graphics and general-purpose computation directly in the browser.', 'ja'),
  P('今日は天気が良いので、公園まで散歩に行きました。桜がとてもきれいでした。', 'en'),
  P('Click "Save" to keep your changes.', 'ja', 'The settings dialog of a photo editing application. The user has modified the brightness.'),
  P('この関数は、入力された配列をソートして返します。', 'en', 'ソフトウェアのAPIドキュメント'),
  P("I can't believe it's already November! Time flies when you're having fun.\nSee you next week.", 'ja'),
];
const para =
  'The history of the city goes back more than a thousand years. Merchants from distant lands brought silk, spices and new ideas, and the small harbor grew into a busy port. Over the centuries, wars, fires and floods destroyed many buildings, but each time the people rebuilt their homes and temples. ';
const longPrompt = P(para.repeat(48) + 'Today, visitors can walk along the old canals and enjoy the quiet atmosphere.', 'ja');
const GEN_STEPS = 40, LONG_STEPS = 8;
const LAYER_NAMES = 'attn_norm|wqkv|attn_q_norm|attn_k_norm|kqv_out|attn_out|attn_post_norm|attn_residual|ffn_norm|ffn_up|ffn_swiglu|ffn_out|ffn_post_norm|l_out';

// ---- native reference ----
function native(...a: string[]) {
  const docker = process.platform === 'win32' ? 'C:/Program Files/Docker/Docker/resources/bin/docker.exe' : 'docker';
  const r = spawnSync(docker, ['run', '--rm', '-v', `${root}/.native:/n`, 'emscripten/emsdk:4.0.20', '/n/ref-dump', '/n/model.gguf', ...a], {
    stdio: 'inherit',
    env: { ...process.env, MSYS_NO_PATHCONV: '1' },
  });
  if (r.status !== 0) throw new Error(`ref-dump ${a.join(' ')} failed`);
}
function ensureNative() {
  const esc = (s: string) => s.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/\t/g, '\\t');
  const need = (f: string) => args.includes('--native') || !existsSync(`${dir}/${f}`);
  mkdirSync(dir, { recursive: true });
  writeFileSync(`${dir}/gen.txt`, prompts.map(esc).join('\n') + '\n');
  writeFileSync(`${dir}/long.txt`, esc(longPrompt) + '\n');
  if (need('gen.jsonl')) native('gen', '/n/ref/gen.txt', '/n/ref/gen.jsonl', String(GEN_STEPS));
  if (need('acts1/index.json')) {
    mkdirSync(`${dir}/acts1`, { recursive: true });
    native('acts', '/n/ref/gen.txt', '/n/ref/acts1', `embd|norm|node_[0-9]+|(${LAYER_NAMES})-[0-9]+`);
  }
  if (quick) return;
  if (need('long.jsonl')) native('gen', '/n/ref/long.txt', '/n/ref/long.jsonl', String(LONG_STEPS));
  if (need('actsL/index.json')) {
    mkdirSync(`${dir}/actsL`, { recursive: true });
    native('acts', '/n/ref/long.txt', '/n/ref/actsL', 'embd|(kqv_out|attn_out|l_out)-[0-9]+');
  }
}

type Gen = { ids: number[]; gen: { id: number; top: [number, number][] }[] };
const readGen = (f: string): Gen[] => readFileSync(`${dir}/${f}`, 'utf8').trim().split('\n').map((l) => JSON.parse(l));

class Acts {
  index: Record<string, number[]>;
  constructor(private d: string) {
    this.index = JSON.parse(readFileSync(`${d}/index.json`, 'utf8'));
  }
  has(name: string) {
    return name in this.index;
  }
  all(name: string) {
    const b = readFileSync(`${this.d}/${name}.f32`);
    return new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  }
  // the values of token t (tensors are token-major; the last layer keeps only the last token)
  tok(name: string, width: number, t: number, nTok: number) {
    const a = this.all(name);
    const rows = a.length / width;
    if (rows !== nTok && t !== nTok - 1) throw new Error(`${name}: only the last token`);
    return a.slice((rows - (nTok - t)) * width, (rows - (nTok - t) + 1) * width);
  }
  // result_norm / result_output are unnamed in the plamo3 graph: the last [1536] and [vocab] nodes
  last(ne0: number) {
    const names = Object.keys(this.index).filter((k) => /^node_\d+$/.test(k) && this.index[k][0] === ne0 && this.index[k][1] === 1);
    names.sort((a, b) => Number(a.slice(5)) - Number(b.slice(5)));
    return names[names.length - 1];
  }
}

const rel = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let e = 0, n = 0;
  for (let i = 0; i < b.length; i++) (e += (a[i] - b[i]) ** 2), (n += b[i] ** 2);
  return Math.sqrt(e / n);
};
const fmt = (x: number) => x.toExponential(1).padStart(8);
const argmax = (a: Float32Array) => {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
};

let failures = 0;
const fail = (msg: string) => {
  failures++;
  console.log(`  FAIL ${msg}`);
};

ensureNative();
const t0 = performance.now();
const model = await RefModel.load(`${root}/.native/model.gguf`);
console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
const gens = readGen('gen.jsonl');
const acts = new Acts(`${dir}/acts1`);
const ids0 = gens[0].ids, n0 = ids0.length, last0 = n0 - 1;
const D = model.dModel, QW = model.nHead * 128;
const width: Record<string, number> = {
  attn_norm: D, wqkv: D, attn_q_norm: QW, attn_k_norm: 128, kqv_out: QW, attn_out: D, attn_post_norm: D, attn_residual: D,
  ffn_norm: D, ffn_up: 2 * model.nFf, ffn_swiglu: model.nFf, ffn_out: D, ffn_post_norm: D, l_out: D,
};
// our capture name -> llama.cpp's (its "wqkv-l" callback is attached to the attn_norm output)
const nat = (name: string) => name.replace(/^attn_norm-/, 'wqkv-');

// ---- 0. single ops on llama.cpp's inputs (q8 emulated): must agree to float rounding ----
{
  console.log(`
[0] single ops on llama.cpp's own inputs (q8_K emulated), prompt 0, all tokens, rel L2:`);
  console.log(`  layer  attn_qkv+q_norm  attn_output    ffn_up  swiglu(1st half gate)  ffn_down`);
  model.emulate = true;
  const sh = (a: Float32Array) => {
    const s = new Float32Array(new SharedArrayBuffer(a.length * 4));
    s.set(a);
    return s;
  };
  let worst = 0;
  for (let l = 0; l < model.nLayer; l++) {
    const L = model.layers[l], F = model.nFf;
    // q norm of the qkv matmul (llama.cpp does not dump qkv itself)
    const qkv = model.matmul(L.attn_qkv, sh(acts.all(`wqkv-${l}`)), n0);
    const qn = new Float32Array(n0 * QW);
    for (let t = 0; t < n0; t++)
      for (let h = 0; h < model.nHead; h++) {
        const o = t * (QW + 256) + h * 128;
        let ss = 0;
        for (let i = 0; i < 128; i++) ss += qkv[o + i] ** 2;
        const r = 1 / Math.sqrt(ss / 128 + model.eps);
        for (let i = 0; i < 128; i++) qn[t * QW + h * 128 + i] = qkv[o + i] * r * L.attn_q_norm[i];
      }
    const e0 = rel(qn, acts.all(`attn_q_norm-${l}`));
    const kq = acts.all(`kqv_out-${l}`);
    const e1 = rel(model.matmul(L.attn_output, sh(kq), kq.length / QW), acts.all(`attn_out-${l}`));
    const fnorm = acts.all(`ffn_norm-${l}`), nf = fnorm.length / D;
    const u = acts.all(`ffn_up-${l}`);
    const e2 = rel(model.matmul(L.ffn_up, sh(fnorm), nf), u);
    const g = new Float32Array(nf * F);
    for (let t = 0; t < nf; t++)
      for (let i = 0; i < F; i++) {
        const a = u[t * 2 * F + i];
        g[t * F + i] = (a / (1 + Math.exp(-a))) * u[t * 2 * F + F + i];
      }
    const sw = acts.all(`ffn_swiglu-${l}`);
    const e3 = rel(g, sw);
    const e4 = rel(model.matmul(L.ffn_down, sh(sw), nf), acts.all(`ffn_out-${l}`));
    worst = Math.max(worst, e0, e1, e2, e3, e4);
    console.log(`  ${String(l).padStart(5)} ${fmt(e0).padStart(16)} ${fmt(e1).padStart(12)} ${fmt(e2).padStart(9)} ${fmt(e3).padStart(22)} ${fmt(e4).padStart(9)}`);
  }
  model.emulate = false;
  console.log(`  worst ${fmt(worst)}`);
  if (worst > 1e-3) fail(`single op error ${worst} > 1e-3`);
}

// ---- 1. isolated layers ----
{
  console.log(`\n[1] isolated layers (llama.cpp input to each layer, its roundings emulated), prompt 0 (${n0} tokens), last token, rel L2:`);
  const names = ['attn_q_norm', 'attn_k_norm', 'kqv_out', 'attn_out', 'attn_residual', 'ffn_up', 'ffn_out', 'l_out'];
  console.log(`  layer ${names.map((n) => n.padStart(13)).join('')}`);
  model.emulate = true;
  let worst = 0;
  for (let l = 0; l < model.nLayer; l++) {
    const x = l === 0 ? acts.all('embd').slice() : acts.all(`l_out-${l - 1}`).slice();
    if (x.length !== n0 * D) throw new Error('unexpected native input shape');
    const got: Record<string, Float32Array> = {};
    model.newSequence().runLayers(x, n0, l, l + 1, (name, data, pos) => {
      if (pos === last0) got[name] = data;
    });
    const errs = names.map((n) => rel(got[`${n}-${l}`], acts.tok(`${n}-${l}`, width[n], last0, n0)));
    worst = Math.max(worst, ...errs);
    console.log(`  ${String(l).padStart(5)} ${errs.map((e) => fmt(e).padStart(13)).join('')}${model.isSwa[l] ? '' : '   (full attention, YaRN)'}`);
  }
  model.emulate = false;
  console.log(`  worst ${fmt(worst)} (q8 rounding flips amplify tiny input differences ~10x inside a layer, see [0])`);
  if (worst > 3e-2) fail(`isolated layer error ${worst} > 3e-2`);
}

// ---- 2. end to end ----
{
  console.log(`\n[2] end to end (exact f32/f64 math vs llama.cpp), prompt 0, last token, rel L2:`);
  const names = ['attn_norm', 'attn_q_norm', 'kqv_out', 'attn_out', 'ffn_out', 'l_out'];
  const got: Record<string, Float32Array> = {};
  const t = performance.now();
  model.newSequence().forward(ids0, (name, data, pos) => {
    if (pos === last0) got[name] = data;
  });
  const ms = performance.now() - t;
  console.log(`  layer ${names.map((n) => n.padStart(12)).join('')}`);
  for (let l = 0; l < model.nLayer; l++) {
    const errs = names.map((n) => rel(got[`${n}-${l}`], acts.tok(nat(`${n}-${l}`), width[n], last0, n0)));
    console.log(`  ${String(l).padStart(5)} ${errs.map((e) => fmt(e).padStart(12)).join('')}`);
  }
  const rn = rel(got.result_norm, acts.all(acts.last(D)));
  const ro = rel(got.result_output, acts.all(acts.last(model.nVocab)));
  console.log(`  result_norm ${fmt(rn)}   result_output (logits) ${fmt(ro)}   (prompt of ${n0} tokens: ${ms.toFixed(0)} ms)`);
  if (rn > 0.1 || ro > 0.1) fail('end-to-end error > 0.1');
}

// ---- 3./4. gen ----
type Div = { prompt: number; step: number; native: number; ours: number; margin: number; ourMargin: number };
function genCheck(label: string, g: Gen, pi: number, capture?: { last: number; got: Record<string, Float32Array> }) {
  const seq = model.newSequence();
  let t = performance.now();
  let logits: Float32Array;
  if (capture) {
    seq.forward(g.ids.slice(0, -1));
    logits = seq.forward(g.ids.slice(-1), (name, data, pos) => {
      if (pos === capture.last) capture.got[name] = data;
    });
  } else logits = seq.forward(g.ids);
  const promptMs = performance.now() - t;
  const divs: Div[] = [];
  let maxTopDiff = 0;
  t = performance.now();
  for (let s = 0; s < g.gen.length; s++) {
    const st = g.gen[s];
    for (const [id, v] of st.top) maxTopDiff = Math.max(maxTopDiff, Math.abs(logits[id] - v));
    const ours = argmax(logits);
    if (ours !== st.id) {
      const sorted = Array.from(logits).sort((a, b) => b - a);
      divs.push({ prompt: pi, step: s, native: st.id, ours, margin: st.top[0][1] - st.top[1][1], ourMargin: sorted[0] - sorted[1] });
    }
    if (s + 1 < g.gen.length) logits = seq.forward([st.id]); // teacher-forced with llama.cpp's token
  }
  const stepMs = (performance.now() - t) / Math.max(1, g.gen.length - 1);
  const ok = divs.every((d) => d.margin < 0.1);
  console.log(
    `  ${label}: ${g.ids.length} prompt tokens (${(promptMs / 1000).toFixed(1)}s), ${g.gen.length} steps (${stepMs.toFixed(0)} ms/step), ` +
      `${g.gen.length - divs.length}/${g.gen.length} argmax equal, max |logit diff| on native top-8 ${maxTopDiff.toFixed(3)}${ok ? '' : '  FAIL'}`,
  );
  for (const d of divs)
    console.log(`    divergence at step ${d.step}: native ${d.native} (margin ${d.margin.toFixed(4)}), ours ${d.ours} (our margin ${d.ourMargin.toFixed(4)})`);
  if (!ok) fail(`${label}: divergence where llama.cpp's margin >= 0.1`);
  return divs;
}

console.log(`\n[3] gen: greedy, ${GEN_STEPS} steps max, teacher-forced with llama.cpp's tokens:`);
gens.forEach((g, i) => genCheck(`prompt ${i}`, g, i));

if (!quick) {
  console.log(`\n[4] long prompt:`);
  const g = readGen('long.jsonl')[0], n = g.ids.length, last = n - 1;
  const actsL = new Acts(`${dir}/actsL`);
  const got: Record<string, Float32Array> = {};
  genCheck(`long prompt`, g, 6, { last, got });
  console.log(`  ${n} tokens; the last token (pos ${last}) sees keys >= ${last - model.window + 1} in window layers. rel L2 vs llama.cpp, last token:`);
  console.log(`  layer  end to end: kqv_out    l_out  | isolated (emulated): kqv_out  no-window kqv_out`);
  model.emulate = true;
  for (let l = 0; l < model.nLayer; l++) {
    const k = actsL.tok(`kqv_out-${l}`, QW, last, n);
    const ee = rel(got[`kqv_out-${l}`], k), el = rel(got[`l_out-${l}`], actsL.tok(`l_out-${l}`, D, last, n));
    // isolated layer on llama.cpp's input, with and without the window
    const iso = (noWindow: boolean) => {
      model.noWindow = noWindow;
      let out: Float32Array | undefined;
      const x = (l === 0 ? actsL.all('embd') : actsL.all(`l_out-${l - 1}`)).slice();
      model.newSequence().runLayers(x, n, l, l + 1, (name, data, pos) => {
        if (pos === last && name === `kqv_out-${l}`) out = data;
      });
      model.noWindow = false;
      return rel(out!, k);
    };
    const ei = iso(false), en = model.isSwa[l] ? iso(true) : NaN;
    console.log(`  ${String(l).padStart(5)} ${fmt(ee).padStart(19)} ${fmt(el)}  | ${fmt(ei).padStart(27)} ${fmt(en).padStart(18)}${model.isSwa[l] ? '' : '   (full attention)'}`);
    if (ei > 1e-2) fail(`layer ${l}: isolated kqv_out error ${ei}`);
    if (model.isSwa[l] && !(en > 10 * ei)) fail(`layer ${l}: the window does not matter?`);
  }
  model.emulate = false;
}

model.close();
console.log(failures ? `\n${failures} FAILED` : '\nall checks passed');
process.exit(failures ? 1 : 0);
