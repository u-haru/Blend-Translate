// PFML3 translation prompt (same as the model's chat_template; BOS is added by the tokenizer).
// Page text must never produce a special token. The tokenizer finds them even with parse_special
// off (they are in its vocabulary trie, as in llama.cpp), so the text itself is defused: every
// special token of PLaMo 3 contains "<|plamo:" or ":plamo|>" (checked in engine/test/prompt.test.ts).
export type Req = { text: string; tgt: string; ctx?: string };

const T = (tag: string) => `<|plamo:tag|>${tag}`;
export const clean = (s: string) => s.replace(/<\|plamo:/g, '<| plamo:').replace(/:plamo\|>/g, ':plamo |>');

// Language codes the content script sends: "en", "zh-hans", "ja(easy)".
export const validLang = (s: unknown): s is string => typeof s === 'string' && /^[a-z]{2,3}(-[a-z]{2,4})?(\(easy\))?$/.test(s);

export function prompt({ text, tgt, ctx }: Req) {
  if (!validLang(tgt)) throw new Error(`bad language: ${tgt}`);
  let p = `${T('dataset')}<|plamo:msg|>translation`;
  if (ctx) p += `${T('context')}<|plamo:msg|>${clean(ctx)}`;
  return p + `${T('input')}<|plamo:msg|>${clean(text)}${T('output')}<|plamo:key|>lang<|plamo:val|>${tgt}<|plamo:msg|>`;
}
