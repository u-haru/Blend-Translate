import type { Status } from './host';
import { errText, t } from './i18n';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const on = $<HTMLInputElement>('on'), tgt = $<HTMLSelectElement>('tgt');
type State = { on: boolean; level: number; tgt: string };

document.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => (el.textContent = t(el.dataset.i18n!)));
$<HTMLAnchorElement>('lic').href = t('licensePlamoFile');

// [name, description, example (<t> = translated, <o> = kept in the original)], in the UI language
const LEVELS = [1, 2, 3, 4, 5].map((i) => [t(`lv${i}`), t(`lv${i}Desc`), t(`lv${i}Ex`)]);

let st: State = { on: false, level: 3, tgt: 'ja' };
const btns = LEVELS.map(([name], i) => {
  const b = document.createElement('button');
  b.append(Object.assign(document.createElement('b'), { textContent: i + 1 }), Object.assign(document.createElement('small'), { textContent: name }));
  b.onclick = () => ((st.level = i + 1), save());
  $('lv').append(b);
  return b;
});

function show() {
  on.checked = st.on;
  tgt.value = st.tgt;
  btns.forEach((b, i) => b.classList.toggle('sel', i + 1 === st.level));
  const [, desc, ex] = LEVELS[st.level - 1];
  $('desc').textContent = desc; // the level's number is the highlighted button
  // "<t>…</t>" / "<o>…</o>" in the example become marks (built as nodes: the text is never parsed as HTML)
  $('sample').replaceChildren(
    ...(t('example') + ex).split(/(<[to]>.*?<\/[to]>)/).map((part) => {
      const m = part.match(/^<([to])>(.*)<\/[to]>$/);
      return m ? Object.assign(document.createElement('mark'), { className: m[1], textContent: m[2] }) : document.createTextNode(part);
    }),
  );
}
const save = () => (show(), chrome.storage.local.set(st));
chrome.storage.local.get(st).then((r) => ((st = r as State), show(), refresh()));
chrome.storage.onChanged.addListener(() => chrome.storage.local.get(st).then((r) => ((st = r as State), show())));
on.onchange = () => {
  st.on = on.checked;
  if (st.on) chrome.runtime.sendMessage({ type: 'init' });
  save();
};
$('retry').onclick = () => chrome.runtime.sendMessage({ type: 'retry' }).catch(() => {});
// The background opens it (and brings an open one to the front). If it didn't (a background from
// before the extension was updated has no handler), the popup opens one itself.
$('openTr').onclick = async () => {
  const ok = await chrome.runtime.sendMessage({ type: 'openTranslator' }).catch(() => false);
  if (ok !== true) await chrome.windows.create({ url: chrome.runtime.getURL('translate.html'), type: 'popup', width: 900, height: 560 });
  window.close();
};
tgt.onchange = () => ((st.tgt = tgt.value), save());

const set = (id: string, text: string, cls = '') => Object.assign($(id), { textContent: text, className: `v ${cls}` });

async function refresh() {
  const s: Status | null = await chrome.runtime.sendMessage({ type: 'status' }).catch(() => null);
  if (!s) set('model', t(st.on ? 'starting' : 'stopped'));
  else if (s.phase === 'download') set('model', t('downloading', s.pct ?? '…'));
  else if (s.phase === 'load') set('model', t('loading'));
  else if (s.phase === 'error') set('model', errText(s), 'err');
  else {
    const busy = s.running + s.queued ? t('busy', s.running + s.queued) : '';
    const speed = s.tps ? ` · ${s.tps.toFixed(0)} tok/s` : '';
    set('model', t('ready') + speed + busy, 'ok');
  }
  $('retry').hidden = s?.phase !== 'error';

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  let p = tab?.id && (await chrome.tabs.sendMessage(tab.id, { type: 'progress' }).catch(() => null));
  // No content script: the tab predates the extension (install/reload). Add one; refused = can't run here.
  if (!p && tab?.id && !injected.has(tab.id)) {
    injected.set(tab.id, await chrome.runtime.sendMessage({ type: 'inject', tab: tab.id }).catch(() => false));
    p = await chrome.tabs.sendMessage(tab.id, { type: 'progress' }).catch(() => null);
  }
  let frac = 0;
  if (!p) set('page', t(tab?.id && injected.get(tab.id) ? 'pagePreparing' : 'pageUnavailable'));
  else if (!st.on) set('page', '—'); // the switch already says off
  else {
    const total = p.done + p.failed + p.pending;
    const sec = (p.ms / 1000).toFixed(1);
    const fail = p.failed ? t('pageFailed', p.failed) : '';
    frac = total ? p.done / total : 0;
    if (p.pending) set('page', t('pageTranslating', p.done, total, sec));
    else if (total) set('page', t('pageDone', p.done, sec) + fail, p.failed && !p.done ? 'err' : 'ok'), (frac = 1);
    else set('page', t('pageNone'));
  }
  $('pbar').style.width = `${frac * 100}%`;
}
const injected = new Map<number, boolean>();
setInterval(refresh, 400);
