// How a text is mixed at each level, shared by the pages (content.ts) and the translator window
// (translate.ts): phrase picking, phrase translation, sentence splitting.
//  Lv1-2: source text, hardest phrases (25% / 50%) replaced by translations
//  Lv3-4: full translation, phrases (50% / 25%) back-translated into the source language
//  Lv5  : full translation

// One model request: the translation of `text` into `to` (with `ctx` as context), null if it failed.
export type Tr = (text: string, to: string, ctx?: string) => Promise<string | null>;
type Chunk = { s: string; at: number };
// A phrase `s` shown as `out`.
export type Rep = { s: string; out: string };

const STOP = new Set(
  ('a an the of to in on at for by with from as and or but nor so if then than that this these those ' +
    'is am are was were be been being do does did have has had it its i you he she we they me him her us them ' +
    'my your his our their not no can will would should could may might must shall which who whom whose what ' +
    'when where why how there here about into over under between through during before after up down out off ' +
    'because while although though since until unless also just only very more most some any all each every such').split(' '),
);

// The language of CJK text, by script (undefined for other scripts).
export function scriptLang(text: string) {
  if (/[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text)) return 'ja';
  if (/\p{Script=Hangul}/u.test(text)) return 'ko';
  if (/\p{Script=Han}/u.test(text)) return 'zh-hans';
}
export const base = (lang: string) => lang.split(/[-(]/)[0];
export const joiner = (lang: string) => (/^(ja|zh)/.test(lang) ? '' : ' ');
export const reEsc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
export const all = async <T,>(ps: Promise<T | null>[]) => {
  const r = await Promise.all(ps);
  return r.some((x) => x == null) ? null : (r as T[]);
};

// Runs of up to 3 (spaced languages) or 6 content words, split at function words/punctuation.
// Intl.Segmenter handles languages without spaces (ja/zh) too.
const segs = new Map<string, Intl.Segmenter>();
function chunks(text: string, lang: string): Chunk[] {
  const loc = lang.replace(/\(.*\)/, '');
  if (!segs.has(loc)) segs.set(loc, new Intl.Segmenter(loc, { granularity: 'word' }));
  const toks: { s: string; at: number; word: boolean }[] = [];
  for (const { segment, index, isWordLike } of segs.get(loc)!.segment(text)) {
    const [a, b] = [toks.at(-2), toks.at(-1)]; // re-join "on-device", "don't"
    if (isWordLike && a?.word && b && /^[-'’]$/.test(b.s)) (a.s += b.s + segment), toks.pop();
    else toks.push({ s: segment, at: index, word: !!isWordLike });
  }
  const max = text.includes(' ') ? 3 : 6; // ja/zh segments are short
  const out: Chunk[] = [];
  let cur: Chunk | null = null, n = 0;
  for (const t of toks) {
    const content = t.word && !STOP.has(t.s.toLowerCase()) && !/^\p{Script=Hiragana}{1,2}$/u.test(t.s);
    if (content && cur && n < max) (cur.s = text.slice(cur.at, t.at + t.s.length)), n++;
    else if (content) cur && out.push(cur), (cur = { s: t.s, at: t.at }), (n = 1);
    else if (!(cur && t.s === ' ')) cur && out.push(cur), (cur = null);
  }
  if (cur) out.push(cur);
  return out;
}

// Phrase translations come out "Sentence cased" or "Title Cased". Take each word's casing from `ctx`
// (the source sentence; a lowercase use wins, and prefixes count so "human" matches "humans").
// Otherwise lowercase Capitalized words of multi-word phrases, and of single words translated from
// kanji/kana (common nouns; names usually come from katakana or Latin script).
const WORD = /[\p{L}\p{N}][\p{L}\p{N}'’-]*/gu;
const CAP = /^\p{Lu}\p{Ll}+$/u;
function recase(s: string, ctx: string, src: string) {
  const ws = s.match(WORD) ?? [];
  const title = ws.length > 1 && (ws.every((w) => CAP.test(w)) || ws.slice(1).every((w) => !/\p{Lu}/u.test(w)));
  const common = !/[\p{Script=Katakana}\p{Script=Latin}]/u.test(src);
  return s.replace(WORD, (w) => {
    const hits = [...ctx.matchAll(new RegExp(`(?<![\\p{L}\\p{N}])${reEsc(w)}`, 'giu'))].map((m) => m[0]);
    if (hits.length) return hits.find((h) => h === h.toLowerCase()) ?? hits[0];
    return (title || common) && CAP.test(w) ? w.toLowerCase() : w;
  });
}
// A phrase translated alone sometimes drags in its context ("上記の図では、〜と想定している"):
// reject outputs with clause/sentence punctuation the phrase itself doesn't have.
function phrase(out: string, src: string, ctx: string) {
  if (!/[。．.!！?？]$/u.test(src)) out = out.replace(/[。．.!！?？]+$/u, '').trim();
  const PUNCT = /[、。，,;；〜~\n]/gu;
  if (!out || (out.match(PUNCT) ?? []).some((p) => !src.includes(p))) return null;
  return recase(out, ctx, src);
}
// Nouns first (no hiragana = no inflection; they translate cleanly alone), then longest = hardest.
const rank = (c: Chunk) => (/\p{Script=Hiragana}/u.test(c.s) ? 0 : 1000) + c.s.length;

// All phrases of a paragraph in one request, one per line (the model keeps line breaks);
// per-phrase requests only if the line count comes back wrong.
// Groups of GROUP lines run as parallel requests (the engine decodes them together).
const GROUP = 6;
async function trLines(tr: Tr, items: string[], to: string, ctx: string): Promise<string[] | null> {
  if (items.length > GROUP) {
    const parts = [];
    for (let i = 0; i < items.length; i += GROUP) parts.push(trLines(tr, items.slice(i, i + GROUP), to, ctx));
    const outs = await Promise.all(parts);
    return outs.some((o) => o == null) ? null : (outs.flat() as string[]);
  }
  const out = await tr(items.join('\n'), to, ctx);
  if (out == null) return null;
  const lines = out.split('\n').map((l) => l.trim());
  if (lines.length === items.length) return lines;
  const each = await Promise.all(items.map((s) => tr(s, to, ctx)));
  return each.some((o) => o == null) ? null : (each as string[]);
}

// Translate a share of `base`'s phrases into `to`; bad phrase translations are dropped.
// Always requests the 50% set, so the 25% level is a cached subset of the same request.
export async function phrases(tr: Tr, base: string, lang: string, ratio: number, to: string, ctx: string): Promise<Rep[] | null> {
  const ranked = chunks(base, lang).sort((a, b) => rank(b) - rank(a) || a.at - b.at);
  const top = (r: number) => ranked.slice(0, Math.max(1, Math.round(ranked.length * r)));
  const all = top(0.5).sort((a, b) => a.at - b.at);
  if (!all.length) return [];
  const want = new Set(top(ratio));
  const outs = await trLines(tr, all.map((c) => c.s), to, ctx);
  if (!outs) return null;
  return all.flatMap((c, k) => {
    const out = want.has(c) && phrase(outs[k], c.s, ctx);
    return out ? [{ s: c.s, out }] : [];
  });
}

// Sentences (short fragments merged into a neighbour). Each sentence is its own request: they
// decode in parallel slots, and short prompts matter since prefill is the slow part on WebGPU.
const sentSegs = new Map<string, Intl.Segmenter>();
export function sentences(text: string, lang: string) {
  const loc = lang.replace(/\(.*\)/, '');
  if (!sentSegs.has(loc)) sentSegs.set(loc, new Intl.Segmenter(loc, { granularity: 'sentence' }));
  const ss: string[] = [];
  for (const { segment } of sentSegs.get(loc)!.segment(text)) {
    const t = segment.trim();
    if (!t) continue;
    if (ss.length && (ss.at(-1)!.length < 25 || t.length < 25)) ss[ss.length - 1] += ' ' + t;
    else ss.push(t);
  }
  return ss;
}

// Plain text with phrases marked: pieces of text and marks (`out` shown, `s` the phrase it replaces).
export type Piece = string | (Rep & { mark: true });
// Marks each phrase (in order) where it occurs in `text` (the text version of content.ts' markText).
export function markPlain(text: string, reps: Rep[]): Piece[] {
  const out: Piece[] = [];
  let at = 0;
  for (const r of reps) {
    const re = new RegExp(reEsc(r.s).replace(/ /g, '\\s+'), 'g');
    re.lastIndex = at;
    const m = re.exec(text);
    if (!m) continue; // not found: skip it and keep searching from `at`
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push({ ...r, mark: true });
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

// A plain-text paragraph mixed at `level`, from `src` into `tgt` (the translator window). Lv3-4
// `put` the plain translation first so the reader isn't waiting on the phrase pass. Marks are
// translations at Lv1-2 and back-translations into the source language at Lv3-4.
export async function mixText(tr: Tr, text: string, src: string, tgt: string, level: number, put: (p: Piece[]) => void): Promise<Piece[] | null> {
  if (base(src) === base(tgt)) return [text]; // already in the target language
  const ss = sentences(text, src);
  if (level <= 2) {
    const reps = await all(ss.map((x) => phrases(tr, x, src, level === 1 ? 0.25 : 0.5, tgt, x)));
    return reps && markPlain(text, reps.flat());
  }
  const outs = await all(ss.map((x) => tr(x, tgt)));
  if (!outs) return null;
  const out = outs.join(joiner(tgt));
  if (level === 5) return [out];
  put([out]);
  const reps = await all(outs.map((o, i) => phrases(tr, o, tgt, level === 3 ? 0.5 : 0.25, src, ss[i])));
  return reps ? markPlain(out, reps.flat()) : [out];
}
