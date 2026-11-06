// Content script: swaps visible paragraphs for a source/target mix chosen by level.
//  Lv1-2: source text, hardest phrases (25% / 50%) replaced by translations
//  Lv3-4: full translation, phrases (50% / 25%) back-translated into the source language
//  Lv5  : full translation
import { errText, t } from './i18n';

type State = { on: boolean; level: number; tgt: string };
type Chunk = { s: string; at: number };

const BLOCKS = 'p,li,h1,h2,h3,h4,h5,h6,blockquote,dd,dt,figcaption,td,th';
const STOP = new Set(
  ('a an the of to in on at for by with from as and or but nor so if then than that this these those ' +
    'is am are was were be been being do does did have has had it its i you he she we they me him her us them ' +
    'my your his our their not no can will would should could may might must shall which who whom whose what ' +
    'when where why how there here about into over under between through during before after up down out off ' +
    'because while although though since until unless also just only very more most some any all each every such').split(' '),
);

// Settings before the user changes anything. Test builds (PLAMO_TEST_LEVEL=n bun build.ts, see
// build.ts) start with translation on at level n, since automated browsers can't open the popup.
const TEST_LEVEL = +(process.env.PLAMO_TEST_LEVEL || 0);
const DEFAULTS: State = { on: TEST_LEVEL > 0, level: TEST_LEVEL || 3, tgt: 'ja' };
let st: State = { ...DEFAULTS };
const orig = new Map<Element, { nodes: Node[]; text: string }>(); // translated element -> original children
const memo = new Map<string, Promise<string | null>>();
const visible = new Set<Element>();
let inited = false;

// A copy left behind by an extension reload/update can't talk to the extension any more. The new
// copy (injected by background.ts) tells it to put the page back and stop, then takes over. The page
// can fire this event too, so a copy only retires once its own extension context is gone.
let retired = false;
document.addEventListener('plm-takeover', () => {
  if (retired || chrome.runtime?.id) return;
  retired = true;
  io.disconnect(), mo?.disconnect();
  for (const [el, o] of orig) el.replaceChildren(...o.nodes);
  document.querySelectorAll('[data-plm]').forEach((el) => (el.removeAttribute('data-plm'), el.classList.remove('plm-busy')));
  pill?.host.remove();
});
document.dispatchEvent(new CustomEvent('plm-takeover'));

// Source language of a paragraph: script for CJK (lang attrs are often missing/wrong), else nearest lang attr.
function langOf(el: Element, text: string) {
  if (/[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text)) return 'ja';
  if (/\p{Script=Hangul}/u.test(text)) return 'ko';
  if (/\p{Script=Han}/u.test(text)) return 'zh-hans';
  const l = el.closest('[lang]')?.getAttribute('lang')?.toLowerCase().split('-')[0];
  return l && /^[a-z]{2,3}$/.test(l) && !['ja', 'ko', 'zh'].includes(l) ? l : 'en'; // the page sets lang: a code, nothing else
}
const base = (lang: string) => lang.split(/[-(]/)[0];

function tr(text: string, to: string, ctx?: string) {
  const key = JSON.stringify([to, text, ctx]);
  if (!memo.has(key)) {
    const p = chrome.runtime.sendMessage({ type: 'tr', text, tgt: to, ctx });
    p.then((r) => r ?? memo.delete(key), () => memo.delete(key)); // don't cache drops
    memo.set(key, p);
  }
  return memo.get(key)!;
}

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
const reEsc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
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

type Rep = { s: string; out: string };

// All phrases of a paragraph in one request, one per line (the model keeps line breaks);
// per-phrase requests only if the line count comes back wrong.
// Groups of GROUP lines run as parallel requests (llama.cpp slots decode them together).
const GROUP = 6;
async function trLines(items: string[], to: string, ctx: string): Promise<string[] | null> {
  if (items.length > GROUP) {
    const parts = [];
    for (let i = 0; i < items.length; i += GROUP) parts.push(trLines(items.slice(i, i + GROUP), to, ctx));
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
async function phrases(base: string, lang: string, ratio: number, to: string, ctx: string): Promise<Rep[] | null> {
  const ranked = chunks(base, lang).sort((a, b) => rank(b) - rank(a) || a.at - b.at);
  const top = (r: number) => ranked.slice(0, Math.max(1, Math.round(ranked.length * r)));
  const all = top(0.5).sort((a, b) => a.at - b.at);
  if (!all.length) return [];
  const want = new Set(top(ratio));
  const outs = await trLines(all.map((c) => c.s), to, ctx);
  if (!outs) return null;
  return all.flatMap((c, k) => {
    const out = want.has(c) && phrase(outs[k], c.s, ctx);
    return out ? [{ s: c.s, out }] : [];
  });
}

// Light text (a dark page): the marks get dark backgrounds, so the text keeps its own color and
// stays readable either way.
function lightText(el: Element) {
  const [r, g, b] = (getComputedStyle(el).color.match(/[\d.]+/g) ?? []).map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 > 0.6;
}

// Wrap each phrase (in order) where it occurs inside a single text node, so links etc. survive.
function markText(root: Node, reps: Rep[], cls: string) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let start = walk.nextNode() as Text | null;
  for (const r of reps) {
    const re = new RegExp(reEsc(r.s).replace(/ /g, '\\s+'));
    walk.currentNode = start ?? root;
    for (let node = start; node; node = walk.nextNode() as Text | null) {
      const m = re.exec(node.data);
      if (!m) continue;
      const hit = node.splitText(m.index);
      start = hit.splitText(m[0].length); // the next phrase is searched for after this one
      const mark = Object.assign(document.createElement('mark'), { className: cls, title: r.s, textContent: r.out });
      hit.replaceWith(mark);
      break;
    } // not found (spans elements, or whitespace differs): skip it and keep searching from `start`
  }
}

const origNodes = (el: Element) => orig.get(el)?.nodes ?? [...el.childNodes];

// Sentences (short fragments merged into a neighbour). Each sentence is its own request: they
// decode in parallel slots, and short prompts matter since prefill is the slow part on WebGPU.
const sentSegs = new Map<string, Intl.Segmenter>();
function sentences(text: string, lang: string) {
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
const joiner = (lang: string) => (/^(ja|zh)/.test(lang) ? '' : ' ');
const all = async <T,>(ps: Promise<T | null>[]) => {
  const r = await Promise.all(ps);
  return r.some((x) => x == null) ? null : (r as T[]);
};

// Inline elements that survive Lv3-5: the paragraph goes to the model as text with
// <a id=1>…</a>-style tags (it keeps them and moves them along with the words they wrap), and
// the translation is rebuilt from shallow clones of the originals, so links stay links.
const KEEP = new Set('A B STRONG EM I U S CODE MARK SUB SUP SMALL ABBR KBD Q CITE DFN TIME VAR SAMP DEL INS'.split(' '));
const DROP = 'script,style,noscript,template,svg';
// Not rendered (display:none, visibility:hidden, hidden attribute...): its text isn't what the reader sees.
const hidden = (n: Element) => n instanceof HTMLElement && n.checkVisibility?.({ visibilityProperty: true }) === false;
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const unesc = (s: string) => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const TAG = /<(\/?)([a-z]+)(?:\s+id=["']?(\d+)["']?)?\s*>/gi;
const strip = (s: string) => unesc(s.replace(TAG, ''));

function markup(nodes: Node[]) {
  const els: Element[] = [];
  const walk = (ns: Iterable<Node>): string => {
    let s = '';
    for (const n of ns) {
      if (n.nodeType === Node.TEXT_NODE) s += esc(n.textContent!);
      else if (n instanceof Element && !n.matches(DROP) && !hidden(n)) {
        if (n.tagName === 'BR') s += ' ';
        const inner = walk(n.childNodes);
        if (!KEEP.has(n.tagName) || !inner.trim()) s += inner;
        else {
          const t = n.tagName.toLowerCase();
          els.push(n);
          s += `<${t} id=${els.length}>${inner}</${t}>`;
        }
      }
    }
    return s;
  };
  return { s: walk(nodes).replace(/\s+/g, ' ').trim(), els };
}

// Nodes for a tagged translation, or null when the tags don't nest or don't match `els`.
function rebuild(out: string, els: Element[]): Node[] | null {
  const root = document.createDocumentFragment();
  const stack: { el: Node; tag: string }[] = [{ el: root, tag: '' }];
  const used = new Set<number>();
  const text = (s: string) => s && stack.at(-1)!.el.appendChild(document.createTextNode(unesc(s)));
  let last = 0;
  for (const m of out.matchAll(TAG)) {
    const [all, close, name, id] = m, tag = name.toLowerCase();
    text(out.slice(last, m.index));
    last = m.index + all.length;
    if (close) {
      if (stack.length < 2 || stack.at(-1)!.tag !== tag) return null;
      stack.pop();
      continue;
    }
    const k = +id - 1, src = els[k];
    if (!id || !src || used.has(k) || src.tagName.toLowerCase() !== tag) return null;
    used.add(k);
    const el = src.cloneNode(false) as Element;
    stack.at(-1)!.el.appendChild(el);
    stack.push({ el, tag });
  }
  text(out.slice(last));
  return stack.length === 1 ? [...root.childNodes] : null;
}

// Merge sentences so that no tag spans two of them.
function balance(ss: string[]) {
  const out: string[] = [];
  let cur = '';
  for (const s of ss) {
    cur = cur ? cur + ' ' + s : s;
    let depth = 0;
    for (const m of cur.matchAll(TAG)) depth += m[1] ? -1 : 1;
    if (depth <= 0) out.push(cur), (cur = '');
  }
  if (cur) out.push(cur);
  return out;
}

// Keep a headline-style link clickable when the translation lost its tags: the paragraph is mostly
// one link (a title, plus maybe a short source link), so the whole translation goes into it.
function keepLink(el: Element, text: string, nodes: Node[]) {
  const links = origNodes(el).flatMap((n) =>
    n instanceof Element ? [...(n.matches('a[href]') ? [n] : []), ...n.querySelectorAll('a[href]')] : [],
  );
  const main = links.sort((a, b) => b.textContent!.length - a.textContent!.length)[0];
  if (!main || main.textContent!.trim().length < text.length * 0.5) return nodes;
  const a = main.cloneNode(false) as Element;
  a.append(...nodes);
  return [a];
}

// New children for `el` at `level`, or null when nothing should change. Lv3-4 `put` the plain
// translation first so the reader isn't waiting on the phrase pass.
const EMBED = 'iframe,frame,object,embed,video,audio,canvas,script';
async function mix(el: Element, text: string, level: number, put: (n: Node[]) => void): Promise<Node[] | null> {
  const src = langOf(el, text);
  if (base(src) === base(st.tgt)) return origNodes(el); // already in the target language
  const ss = sentences(text, src);
  if (level <= 2) {
    // phrases are picked and translated per sentence, with that sentence as context
    const reps = await all(ss.map((x) => phrases(x, src, level === 1 ? 0.25 : 0.5, st.tgt, x)));
    if (!reps) return null;
    // The marks go into a deep copy of the paragraph. Embedded content would reload (and fire its
    // handlers again) in a copy, so such paragraphs stay as they are.
    if (origNodes(el).some((n) => n instanceof Element && (n.matches(EMBED) || n.querySelector(EMBED)))) return origNodes(el);
    const box = document.createElement('div');
    box.append(...origNodes(el).map((n) => n.cloneNode(true)));
    markText(box, reps.flat(), lightText(el) ? 'plm plm-dk' : 'plm');
    return [...box.childNodes];
  }
  // sentences carry the paragraph's inline tags (links, bold, code...), see markup()
  const { s: marked, els } = markup(origNodes(el));
  if (strip(marked).length > 2000) return null; // innerText was checked when scanning; this is the text sent
  const ms = balance(sentences(marked, src));
  // With tags the model sometimes copies a short sentence (a title) unchanged; then the sentence is
  // translated again as plain text, and the tags (links) are given up for this paragraph.
  let plain = false;
  const outs = await all(
    ms.map(async (x) => {
      const o = await tr(x, st.tgt);
      if (o !== x || !els.length) return o;
      const p = await tr(strip(x), st.tgt);
      if (p == null || p === strip(x)) return o;
      plain = true;
      return esc(p);
    }),
  );
  if (!outs) return null;
  const out = outs.join(joiner(st.tgt));
  const build = () => (!plain && rebuild(out, els)) || keepLink(el, text, [document.createTextNode(strip(out))]);
  if (level === 5) return build();
  put(build());
  // back-translate phrases of each translated sentence, with its source sentence as context
  const reps = await all(outs.map((o, i) => phrases(strip(o), st.tgt, level === 3 ? 0.5 : 0.25, src, strip(ms[i]))));
  if (!reps) return null; // the plain translation stays
  const box = document.createElement('span');
  box.append(...build());
  markText(box, reps.flat(), lightText(el) ? 'plm-src plm-dk' : 'plm-src');
  return [...box.childNodes];
}

async function render(el: Element) {
  if (retired) return;
  el.classList.remove('plm-busy');
  if (!st.on) {
    const o = orig.get(el);
    if (o) el.replaceChildren(...o.nodes), orig.delete(el); // the original nodes, listeners intact
    return;
  }
  const text = orig.get(el)?.text ?? (el as HTMLElement).innerText.trim();
  const want = `${st.tgt}/${st.level}`;
  el.setAttribute('data-plm', want);
  el.classList.add('plm-busy');
  const current = () => el.getAttribute('data-plm') === want && st.on; // settings unchanged meanwhile
  const put = (nodes: Node[]) => {
    if (!current()) return;
    if (!orig.has(el)) orig.set(el, { nodes: [...el.childNodes], text });
    el.replaceChildren(...nodes);
  };
  const g = begin();
  const nodes = await mix(el, text, st.level, put).catch(() => null);
  end(g, nodes != null);
  if (!current() || retired) return;
  el.classList.remove('plm-busy');
  if (nodes) put(nodes);
  else void retryLater(el);
}

// Paragraphs that failed because the model isn't available (download failed, ...) are tried again
// every 10 s while on screen; each try also lets the host retry loading (with its own backoff).
const failedEls = new Set<Element>();
let retryT = 0;
async function retryLater(el: Element) {
  const s = await chrome.runtime.sendMessage({ type: 'status' }).catch(() => null);
  if (s?.phase === 'ready') return; // the text itself failed: trying again won't help
  failedEls.add(el);
  retryT ||= window.setTimeout(() => {
    retryT = 0;
    const els = [...failedEls].filter((e) => visible.has(e));
    failedEls.clear();
    if (st.on) els.forEach(render);
  }, 10_000);
}

// Progress of this page, shown in a corner pill and in the popup.
const prog = { gen: 0, pending: 0, done: 0, failed: 0, t0: 0, ms: 0 };
let pill: { host: HTMLElement; box: HTMLElement; text: HTMLElement; bar: HTMLElement } | null = null;
let ticker = 0, shown = false, hideT = 0;
function begin() {
  if (!prog.pending) Object.assign(prog, { done: 0, failed: 0, t0: performance.now() });
  prog.pending++;
  ticker ||= window.setInterval(tick, 300);
  return prog.gen;
}
function end(gen: number, ok: boolean) {
  if (gen !== prog.gen) return; // from before a settings change
  prog.pending--;
  ok ? prog.done++ : prog.failed++;
  if (!prog.pending) prog.ms = performance.now() - prog.t0;
}
function say(msg: string, frac: number, kind: string) {
  if (!pill) {
    const host = document.createElement('plm-pill'); // unknown tag: never scanned or styled by the page
    const root = host.attachShadow({ mode: 'closed' });
    const style = document.createElement('style');
    style.textContent = `
      div{position:fixed;right:16px;bottom:16px;z-index:2147483647;pointer-events:none;overflow:hidden;
        font:500 13px/1.2 system-ui,sans-serif;color:#fff;background:#222d;border-radius:999px;padding:8px 14px;
        box-shadow:0 2px 10px #0004;transition:opacity .4s}
      .done{background:#1a7f37e6} .err{background:#b42318e6} .hide{opacity:0}
      i{position:absolute;left:0;bottom:0;height:3px;background:#7cc4ff}`;
    const div = document.createElement('div');
    div.append(document.createElement('span'), document.createElement('i'));
    root.append(style, div);
    const box = root.querySelector('div')!;
    pill = { host, box, text: box.querySelector('span')!, bar: box.querySelector('i')! };
  }
  if (!pill.host.isConnected) document.documentElement.append(pill.host);
  clearTimeout(hideT);
  pill.box.className = kind;
  pill.text.textContent = msg;
  pill.bar.style.width = `${frac * 100}%`;
}
async function tick() {
  if (prog.pending) {
    if (performance.now() - prog.t0 < 400) return; // instant work (cache, same language): no pill
    const s = await chrome.runtime.sendMessage({ type: 'status' }).catch(() => null);
    if (!prog.pending) return;
    const total = prog.done + prog.failed + prog.pending;
    if (s?.phase === 'download') say(t('pillDownload', s.pct ?? '…'), (s.pct ?? 0) / 100, '');
    else if (s?.phase === 'load') say(t('pillLoading'), 0, '');
    else if (s?.phase === 'error') say(errText(s), 0, 'err');
    else say(t('pillTranslating', prog.done, total), prog.done / total, '');
    shown = true;
    return;
  }
  clearInterval(ticker), (ticker = 0);
  if (!shown || !pill) return;
  shown = false;
  const f = prog.failed ? t('pageFailed', prog.failed) : '';
  say(t('pillDone', prog.done, (prog.ms / 1000).toFixed(1)) + f, 1, prog.failed && !prog.done ? 'err' : 'done');
  hideT = window.setTimeout(() => pill!.box.classList.add('hide'), 2500);
}
chrome.runtime.onMessage.addListener((msg, _s, reply) => {
  if (msg.type === 'progress') reply({ on: st.on, ...prog, ms: prog.pending ? performance.now() - prog.t0 : prog.ms });
});

const io = new IntersectionObserver(
  (es) => es.forEach((e) => (e.isIntersecting ? (visible.add(e.target), render(e.target)) : visible.delete(e.target))),
  { rootMargin: '300px' },
);

// Prose only: UI chrome (menus, buttons, labels, file names...) breaks when rewritten.
const SKIP =
  '[contenteditable],pre,code,kbd,samp,nav,[role=navigation],[role=menu],[role=menubar],[role=tab],' +
  'button,[role=button],label,select,textarea,script,style,noscript,svg';
const INTERACTIVE = 'button,input,select,textarea,[role=button],[role=tab],[role=menuitem],[role=checkbox]';
const seen = new WeakSet<Element>();
// Also bare headline links (news cards) that sit outside any block; translating inside <a> keeps it a link.
const TARGETS = BLOCKS + ',a[href]';
function scan(root: Element | Document) {
  const loose = looseText(root);
  const els = root instanceof Element && root.matches(TARGETS) ? [root] : [...root.querySelectorAll(TARGETS)];
  for (const el of [...loose, ...els]) {
    if (seen.has(el) || el.querySelector(BLOCKS) || el.closest(SKIP) || el.querySelector(INTERACTIVE)) continue;
    const link = el.tagName === 'A';
    // the enclosing block (or loose text box) handles it
    if (link && (el.parentElement?.closest(BLOCKS) || loose.some((b) => b.contains(el)))) continue;
    const t = (el as HTMLElement).innerText?.trim() ?? '';
    const words = t.includes(' ') ? t.split(/\s+/).length : t.length / 2; // CJK: ~2 chars a word
    if (t.length > 2000 || !/\p{L}/u.test(t) || words < (/^H\d$/.test(el.tagName) ? 1 : 3)) continue;
    // Mostly short links (file lists, tags, menus): identifiers, not prose. One link in a sentence
    // ("For other uses, see X") is prose.
    const links = [...el.querySelectorAll('a')].map((a) => a.innerText.trim()).filter(Boolean);
    if (links.length > 1 && links.join('').length >= t.length / 2 && links.every((l) => l.split(/\s+/).length < 3)) continue;
    seen.add(el);
    io.observe(el);
  }
}

// Text outside any paragraph-like tag (sites that lay out text in div/span). Around a text node of
// 3+ words: the nearest box (non-inline element) if everything in it is inline, else the outermost
// inline element holding the text, if that is all inline (a headline styled inline next to a <p>).
// Text sitting directly in a box beside blocks (no element of its own) is left alone.
const isInline = (e: Element) => /^inline|^contents$/.test(getComputedStyle(e).display);
// (a paragraph tag counts as a block even when styled inline: it's translated on its own)
const allInline = (e: Element) =>
  [...e.querySelectorAll('*')].every((c) => !c.matches(BLOCKS) && (isInline(c) || getComputedStyle(c).display === 'none'));
function looseText(root: Element | Document): Element[] {
  const out = new Set<Element>();
  const walk = document.createTreeWalker(root instanceof Document ? root.body : root, NodeFilter.SHOW_TEXT);
  for (let n: Node | null; (n = walk.nextNode()); ) {
    const par = n.parentElement;
    if (!par || (n as Text).data.trim().split(/\s+/).length < 3 || par.closest(TARGETS + ',' + SKIP + ',[data-plm],plm-pill')) continue;
    let box: Element | null = par, top: Element | null = null;
    while (box && box !== document.body && isInline(box)) (top = box), (box = box.parentElement);
    if (!box || box === document.body) continue;
    if (allInline(box)) out.add(box);
    else if (top && allInline(top)) out.add(top);
  }
  return [...out];
}

let mo: MutationObserver | null = null;
function start() {
  if (inited) return [...visible].forEach(render);
  inited = true;
  scan(document);
  // Pick up content added later (SPAs, infinite scroll); our own rewrites happen inside [data-plm].
  let added: Element[] = [], timer = 0;
  mo = new MutationObserver((ms) => {
    // an addition inside a block that was too short or empty when scanned (content rendered later)
    // makes the block itself a candidate again
    for (const m of ms)
      for (const n of m.addedNodes) {
        const el = n instanceof Element ? n : n.parentElement;
        if (el && !el.closest('[data-plm]')) added.push(el.parentElement?.closest(BLOCKS) ?? el);
      }
    clearTimeout(timer);
    timer = window.setTimeout(() => added.splice(0).forEach((n) => n.isConnected && scan(n)), 300);
  });
  mo.observe(document.body, { childList: true, subtree: true });
}

async function apply(next: State) {
  if (retired) return;
  st = next;
  Object.assign(prog, { gen: prog.gen + 1, pending: 0 });
  shown = false;
  pill?.box.classList.add('hide');
  chrome.runtime.sendMessage({ type: 'reset' }).catch(() => {});
  if (!st.on) return new Set([...orig.keys(), ...visible]).forEach(render);
  await chrome.runtime.sendMessage({ type: 'init' });
  start();
}

chrome.storage.local.get(DEFAULTS).then((s) => void ((s as State).on && apply(s as State)));
chrome.storage.onChanged.addListener(() =>
  chrome.storage.local.get(DEFAULTS).then((s) => apply(s as State)),
);
