// The translator (translate.html): a text box translated as you type, mixed at a level like the
// pages (see blend.ts). The same UI runs as the extension's translator window (translate.ts, the
// model host behind messages) and as the web page (web.ts, the model host in the page itself).
// Each line is a paragraph of its own, so an edit only re-translates the lines it touched.
import { joiner, mixText, scriptLang, type Piece } from './blend';
import type { Status } from './host';
import { errText, t } from './i18n';

export type State = { level: number; src: string; tgt: string };
// Where the translations, the model status and the saved settings come from.
export type Backend = {
  tr(text: string, tgt: string, ctx?: string): Promise<string | null>;
  reset(): void; // drop this translator's waiting requests
  init(): Promise<unknown>; // get the model loading
  retry(): void;
  status(): Promise<Status | null>; // null: not loading yet
  // shown instead of the status before the model is loading, with a button that starts it
  idle?: { text: string; button: string; go(): void };
  load(): Promise<{ st: State; text: string }>;
  save(st: State): void;
  saveText(text: string): void;
  popup: boolean; // a small window that closes when it loses focus
};

export function translator(b: Backend) {

  const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const text = $<HTMLTextAreaElement>('text'), out = $('out');
  const srcSel = $<HTMLSelectElement>('src'), tgtSel = $<HTMLSelectElement>('tgt');

  document.title = t('translatorTitle');
  document.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => (el.textContent = t(el.dataset.i18n!)));
  text.placeholder = t('srcPlaceholder');
  out.dataset.ph = t('outPlaceholder');

  let st: State = { level: 3, src: '', tgt: 'ja' };
  const save = () => b.save(st);

  const btns = [1, 2, 3, 4, 5].map((i) => {
    const b = document.createElement('button');
    b.append(Object.assign(document.createElement('b'), { textContent: i }), Object.assign(document.createElement('small'), { textContent: t(`lv${i}`) }));
    b.title = t(`lv${i}Desc`);
    b.onclick = () => ((st.level = i), save(), show(), schedule(0));
    $('lv').append(b);
    return b;
  });
  function show() {
    srcSel.value = st.src;
    tgtSel.value = st.tgt;
    btns.forEach((b, i) => b.classList.toggle('sel', i + 1 === st.level));
  }

  // Source language when it is left on auto: CJK by script, Latin-script languages by common words.
  const HINTS: Record<string, Set<string>> = Object.fromEntries(
    Object.entries({
      en: 'the and is are of to in that it for with on was this you not be have',
      fr: 'le les des est et une un du que qui dans pour pas sur avec ce il je vous nous au',
      de: 'der die das und ist nicht ein eine zu den mit sich auf für ich sie es wir dem',
      es: 'el los las y es un una que en por para con no se lo como más pero del al',
    }).map(([k, v]) => [k, new Set(v.split(' '))]),
  );
  function detect(s: string) {
    const cjk = scriptLang(s);
    if (cjk) return cjk;
    const words = s.toLowerCase().match(/\p{L}+/gu) ?? [];
    let best = 'en', most = 0;
    for (const [lang, set] of Object.entries(HINTS)) {
      const n = words.filter((w) => set.has(w)).length;
      if (n > most) (best = lang), (most = n);
    }
    return best;
  }
  const langName = (code: string) => [...srcSel.options].find((o) => o.value === code)?.textContent ?? code;

  // Model requests: finished ones are kept; ones in flight are forgotten when the host is told to drop
  // this window's queue (it answers them null), so they are asked again.
  const done = new Map<string, string>();
  let pending = new Map<string, Promise<string | null>>();
  function tr(s: string, to: string, ctx?: string): Promise<string | null> {
    const k = JSON.stringify([to, s, ctx]);
    if (done.has(k)) return Promise.resolve(done.get(k)!);
    let p = pending.get(k);
    if (!p) {
      p = b.tr(s, to, ctx).then(
        (r) => (r != null && done.set(k, r), r),
        () => null,
      );
      const mine = p;
      p.finally(() => pending.get(k) === mine && pending.delete(k));
      pending.set(k, p);
    }
    return p;
  }

  // Long lines go as parts of whole sentences (the host takes up to 4000 characters).
  const MAX_PART = 1500;
  const sentSeg = new Intl.Segmenter(undefined, { granularity: 'sentence' });
  function parts(line: string): string[] {
    if (line.length <= MAX_PART) return [line];
    const res: string[] = [];
    let cur = '';
    for (let { segment: s } of sentSeg.segment(line)) {
      while (s.length > MAX_PART) cur && res.push(cur), (cur = ''), res.push(s.slice(0, MAX_PART)), (s = s.slice(MAX_PART));
      if (cur.length + s.length > MAX_PART) res.push(cur), (cur = '');
      cur += s;
    }
    if (cur) res.push(cur);
    return res;
  }

  // Mixed lines by [source, target, level, line]; a line still being translated shows what it has so far.
  const mixed = new Map<string, Piece[]>();
  let gen = 0, failed = false;
  async function run() {
    const my = ++gen;
    const lines = text.value.split('\n');
    const src = st.src || detect(text.value);
    $('detected').textContent = st.src || !text.value.trim() ? '' : t('detected', langName(src));
    const { level, tgt } = st;
    const key = (l: string) => JSON.stringify([src, tgt, level, l]);
    const shown = lines.map((l) => mixed.get(key(l)) ?? (l.trim() ? null : [l]));
    const partial: (Piece[] | null)[] = lines.map(() => null); // Lv3-4: the plain translation, before the marks
    failed = false;
    const draw = () => my === gen && render(shown);
    draw();
    const todo = lines.map((l, i) => [l, i] as const).filter(([, i]) => !shown[i]);
    if (!todo.length) return;
    // work queued for text that is gone is dropped; what is still needed is asked again
    if (pending.size) b.reset(), (pending = new Map());
    await b.init().catch(() => {});
    if (my !== gen) return;
    // the host takes the newest request first: start from the bottom so the top comes first
    for (const [l, i] of [...todo].reverse()) {
      const ps = parts(l.trim());
      const got: (Piece[] | null)[] = ps.map(() => null);
      const join = () => got.flatMap((g, j) => [...(j ? [joiner(level <= 2 ? src : tgt)] : []), ...(g ?? [ps[j]])]);
      Promise.all(
        ps.map((p, j) =>
          mixText(tr, p, src, tgt, level, (early) => ((got[j] = early), (partial[i] = join()), draw())).then((r) => (r && (got[j] = r), r)),
        ),
      ).then((rs) => {
        if (my !== gen) return;
        if (rs.some((r) => r == null)) failed = true;
        else mixed.set(key(l), (shown[i] = join()));
        draw();
      });
    }
    // until a line is done: its source text, or the plain translation (Lv3-4) once there is one
    function render(rows: (Piece[] | null)[]) {
      let busy = 0;
      out.replaceChildren(
        ...(text.value.trim()
          ? rows.map((r, i) => {
              const div = document.createElement('div');
              if (!r) busy++, div.classList.add('p');
              const pieces = r ?? partial[i] ?? [lines[i]];
              div.append(...pieces.map((p) => (typeof p === 'string' ? p : Object.assign(document.createElement('mark'), {
                className: level <= 2 ? 't' : 'o', textContent: p.out, title: p.s }))));
              if (!div.textContent) div.textContent = '​'; // an empty line keeps its height
              return div;
            })
          : []),
      );
      $<HTMLButtonElement>('copy').disabled = !text.value.trim() || busy > 0;
      $('state').textContent = busy ? t(failed ? 'trFailed' : 'trTranslating') : '';
    }
  }

  let timer = 0;
  const schedule = (ms = 400) => (clearTimeout(timer), (timer = setTimeout(run, ms) as unknown as number));
  const typed = () => {
    $('count').textContent = String(text.value.length);
    b.saveText(text.value);
  };
  text.oninput = () => (typed(), schedule());
  text.onkeydown = (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) e.preventDefault(), schedule(0);
  };
  $('clear').onclick = () => {
    text.value = '';
    typed(), schedule(0);
    text.focus();
  };
  $('copy').onclick = async () => {
    await navigator.clipboard.writeText([...out.children].map((d) => d.textContent!.replace(/​/g, '')).join('\n'));
    $('copy').textContent = t('copied');
    setTimeout(() => ($('copy').textContent = t('copy')), 1200);
  };
  srcSel.onchange = () => ((st.src = srcSel.value), save(), schedule(0));
  tgtSel.onchange = () => ((st.tgt = tgtSel.value), save(), schedule(0));

  b.load().then((saved) => {
    st = saved.st;
    show();
    if (!text.value) text.value = saved.text;
    text.setSelectionRange(text.value.length, text.value.length);
    typed(), run();
  });

  // A small window that goes away when you click elsewhere. Checked a moment later: focus can leave
  // the document briefly (e.g. the select dropdowns) without leaving the window.
  if (b.popup) window.addEventListener('blur', () => setTimeout(() => document.hasFocus() || window.close(), 150));

  // Model status, as in the popup.
  const model = $('model');
  const retry = $('retry');
  let wasReady = true;
  async function status() {
    const s = await b.status().catch(() => null);
    let msg = '', cls = '';
    if (!s) msg = b.idle?.text ?? t('starting');
    else if (s.phase === 'download') msg = t('downloading', s.pct ?? '…');
    else if (s.phase === 'load') msg = t('loading');
    else if (s.phase === 'error') (msg = errText(s)), (cls = 'err');
    else (msg = t('ready') + (s.tps ? ` · ${s.tps.toFixed(0)} tok/s` : '')), (cls = 'ok');
    Object.assign(model, { textContent: msg, className: cls });
    // the button: retry after an error, or (web page) start the model
    const idle = !s && b.idle;
    retry.hidden = !idle && s?.phase !== 'error';
    retry.textContent = idle ? idle.button : t('retry');
    retry.onclick = () => (idle ? idle.go() : b.retry());
    // lines that failed while the model wasn't there are asked again once it is
    const ready = s?.phase === 'ready';
    if (ready && !wasReady && failed) schedule(0);
    wasReady = ready;
  }
  // Starts the model so it is ready by the time something is typed.
  b.init().catch(() => {});
  status();
  setInterval(status, 500);
}
