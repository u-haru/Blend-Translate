// bun engine/ref/dump.ts "<prompt ids comma-separated>" OUT.json [names regex]
//
// Runs the CPU reference on the prompt (ids as given: include BOS 1 yourself) and writes the
// intermediates of the LAST prompt token whose names match the regex (default: all; names are
// listed in forward.ts, e.g. "attn_norm-0", "attn_q_norm-3", "l_out-15", "result_norm") plus the
// top-20 logits. MODEL=path overrides .native/model.gguf; EMULATE=1 mimics llama.cpp CPU roundings.
// Output:
//   { "ids": [...], "pos": last position, "top": [[id, logit], ...20],
//     "tensors": { "<name>": [floats...] } }
import { fileURLToPath } from 'node:url';
import { RefModel } from './forward';

const [idsArg, out, re = '.*'] = process.argv.slice(2);
if (!idsArg || !out) {
  console.error('usage: bun engine/ref/dump.ts "<ids comma-separated>" OUT.json [names regex]');
  process.exit(1);
}
const ids = idsArg.split(',').map((s) => Number(s.trim()));
const match = new RegExp(`^(?:${re})$`);
const model = await RefModel.load(process.env.MODEL ?? fileURLToPath(new URL('../../.native/model.gguf', import.meta.url)), { emulateLlamaCpu: !!process.env.EMULATE });
const last = ids.length - 1;
const tensors: Record<string, number[]> = {};
const seq = model.newSequence();
if (ids.length > 1) seq.forward(ids.slice(0, -1)); // no capture for the earlier tokens (faster)
const logits = seq.forward(ids.slice(-1), (name, data, pos) => {
  if (pos === last && match.test(name)) tensors[name] = Array.from(data);
});
const top = Array.from(logits.keys())
  .sort((a, b) => logits[b] - logits[a])
  .slice(0, 20)
  .map((i) => [i, logits[i]]);
await Bun.write(out, JSON.stringify({ ids, pos: last, top, tensors }));
console.log(`wrote ${Object.keys(tensors).length} tensors, top-1 ${top[0][0]} (${top[0][1].toFixed(4)}) to ${out}`);
model.close();
