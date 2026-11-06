// Tokenizer vs native llama.cpp: `bun engine/test/tokenizer.test.ts [path/to/model.gguf]`
// Reference data in engine/test/data/tokenizer/ comes from `.native/ref-dump` (tok, pieces);
// regenerate with .native/tok/gen-corpus.ts, ref-dump, .native/tok/pack.ts.
import { openSync, readSync, closeSync, readFileSync } from 'fs';
import { join } from 'path';
import { parseGguf } from '../gguf';
import { Tokenizer } from '../tokenizer';

const root = join(import.meta.dir, '..', '..');
const dataDir = join(import.meta.dir, 'data', 'tokenizer');
const modelPath = process.argv[2] ?? join(root, '.native', 'model.gguf');

// header only (tokenizer metadata is ~4 MB)
const fd = openSync(modelPath, 'r');
const head = new Uint8Array(16 << 20);
const got = readSync(fd, head, 0, head.length, 0);
closeSync(fd);
const { meta } = parseGguf(head.subarray(0, got));

let t0 = performance.now();
const tok = Tokenizer.fromGguf(meta);
const buildMs = performance.now() - t0;

const unescape = (s: string) => s.replace(/\\(.)/g, (_, c: string) => (c === 'n' ? '\n' : c === 't' ? '\t' : c));
const rawLines = readFileSync(join(dataDir, 'corpus.txt'), 'utf8').split('\n');
rawLines.pop(); // file ends with '\n'
const lines = rawLines.map((l) => unescape(l.endsWith('\r') ? l.slice(0, -1) : l));
const refIds = readFileSync(join(dataDir, 'ids.jsonl'), 'utf8').trim().split('\n').map((l) => (JSON.parse(l) as { ids: number[] }).ids);
if (refIds.length !== lines.length) throw new Error(`corpus has ${lines.length} lines, ids.jsonl ${refIds.length}`);

let fails = 0;
const fail = (msg: string) => {
  if (++fails <= 20) console.log('FAIL', msg);
};

// 1. ids
let idMatch = 0, roundTrip = 0, nTokens = 0;
lines.forEach((text, i) => {
  const ids = tok.encode(text);
  nTokens += ids.length;
  const ref = refIds[i];
  if (ids.length === ref.length && ids.every((v, k) => v === ref[k])) idMatch++;
  else fail(`ids line ${i + 1} ${JSON.stringify(text).slice(0, 120)}\n  got ${JSON.stringify(ids)}\n  ref ${JSON.stringify(ref)}`);
  // U+EE00 is the tokenizer's segment-boundary marker: llama.cpp drops it, so it cannot round-trip
  const back = tok.decode(ids);
  if (back === text.toWellFormed().replaceAll('', '')) roundTrip++;
  else fail(`decode line ${i + 1} ${JSON.stringify(text).slice(0, 120)} -> ${JSON.stringify(back).slice(0, 120)}`);
});

// 2. pieces for every id
const packed = Bun.gunzipSync(readFileSync(join(dataDir, 'pieces.bin.gz')));
const pv = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
const nPieces = pv.getUint32(0, true);
if (nPieces !== tok.nVocab) fail(`vocab size ${tok.nVocab} vs ref ${nPieces}`);
let pieceMatch = 0;
for (let id = 0, o = 4 + 2 * nPieces; id < nPieces; id++) {
  const len = pv.getUint16(4 + 2 * id, true);
  const ref = packed.subarray(o, o + len);
  o += len;
  const p = tok.piece(id);
  if (p.length === len && p.every((b, k) => b === ref[k])) pieceMatch++;
  else fail(`piece ${id}: got [${p}] ref [${ref}]`);
}

// 3. API details
const bosIds = tok.encode('hi', { addBos: true });
if (bosIds[0] !== 1 || tok.bos !== 1) fail(`addBos: ${bosIds}`);
if (tok.encode('', { addBos: true }).join() !== '1') fail('empty + bos');
// parseSpecial false only skips the partition step; plain text tokenizes the same either way
if (tok.encode('Hello, world!', { parseSpecial: false }).join() !== tok.encode('Hello, world!').join()) fail('parseSpecial false');
for (const id of [1, 2, 16]) if (!tok.isEog(id)) fail(`isEog(${id})`);
for (const id of [0, 3, 17, 18, 19, 1000]) if (tok.isEog(id)) fail(`!isEog(${id})`);

// 4. speed: the longest corpus line (the 2000-char mixed text)
const speedText = lines.reduce((a, b) => (b.length > a.length ? b : a));
for (let i = 0; i < 20; i++) tok.encode(speedText);
const reps = 200;
t0 = performance.now();
for (let i = 0; i < reps; i++) tok.encode(speedText);
const encMs = (performance.now() - t0) / reps;
const totalChars = lines.reduce((a, l) => a + l.length, 0);
t0 = performance.now();
for (const l of lines) tok.encode(l);
const corpusMs = performance.now() - t0;

console.log(`lines ${lines.length}, tokens ${nTokens}: ids match ${idMatch}/${lines.length}, decode round-trip ${roundTrip}/${lines.length}`);
console.log(`pieces match ${pieceMatch}/${nPieces}`);
console.log(`build ${buildMs.toFixed(0)} ms; encode ${speedText.length} chars (${tok.encode(speedText).length} tokens): ${encMs.toFixed(3)} ms; whole corpus (${totalChars} chars): ${corpusMs.toFixed(1)} ms`);
console.log(fails ? `FAILED (${fails})` : 'OK');
process.exit(fails ? 1 : 0);
