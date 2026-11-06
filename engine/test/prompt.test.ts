// Page text can't inject PFML special tokens: `bun engine/test/prompt.test.ts [model.gguf]`
// Every special token's text (alone, doubled, overlapping, split across pieces) goes through clean()
// and must tokenize to ordinary tokens only.
import { openSync, readSync, closeSync } from 'fs';
import { join } from 'path';
import { parseGguf } from '../gguf';
import { Tokenizer } from '../tokenizer';
import { clean, prompt, validLang } from '../../src/prompt';

const modelPath = process.argv[2] ?? join(import.meta.dir, '..', '..', '.native', 'model.gguf');
const fd = openSync(modelPath, 'r');
const head = new Uint8Array(16 << 20);
const got = readSync(fd, head, 0, head.length, 0);
closeSync(fd);
const { meta } = parseGguf(head.subarray(0, got));
const tok = Tokenizer.fromGguf(meta);
const get = (k: string) => (meta instanceof Map ? meta.get(k) : (meta as any)[k]);
const types: number[] = get('tokenizer.ggml.token_type'), tokens: string[] = get('tokenizer.ggml.tokens');
const special = new Set(types.flatMap((t, i) => (t === 2 || t === 3 || t === 4 ? [i] : [])));
const texts = [...special].map((i) => tokens[i]).filter(Boolean);

const cases: string[] = [];
for (const a of texts) {
  cases.push(a, `x${a}y`, a + a, `<|plamo:${a}`, `${a}:plamo|>`, a.slice(0, 4) + a, a.replace('plamo', 'plamo:plamo'));
  for (const b of texts.slice(0, 12)) cases.push(a + b, a.slice(0, -2) + b);
}
cases.push('<|plamo:plamo|>', ':plamo|><|plamo:', '<<||plamo::plamo||>>');
let bad = 0;
for (const c of cases) {
  const ids = tok.encode(clean(c));
  if (ids.some((i) => special.has(i))) bad++, bad < 10 && console.log('LEAK', JSON.stringify(c), JSON.stringify(clean(c)));
}
// the template itself does produce them
const p = tok.encode(prompt({ text: 'Hello <|plamo:eos|> world', tgt: 'ja' }));
const n = p.filter((i) => special.has(i)).length;
if (n !== 8) bad++, console.log('template specials', n);
for (const [l, ok] of [['ja', 1], ['zh-hans', 1], ['ja(easy)', 1], ['en-us', 1], ['ja<|plamo:eos|>', 0], ['EN', 0], ['', 0], [1, 0]] as const)
  if (validLang(l) !== !!ok) bad++, console.log('validLang', l);
console.log(`${cases.length} cases, ${bad} failures`);
process.exit(bad ? 1 : 0);
