import type { Status } from './offscreen';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const on = $<HTMLInputElement>('on'), tgt = $<HTMLSelectElement>('tgt');
type State = { on: boolean; level: number; tgt: string };

// [name, description, example (en→ja; <t> = translated, <o> = kept in the original)]
const LEVELS = [
  ['少し', '原文のまま、難しい語句 25% を訳語に', 'A browser extension for <t>オンデバイス翻訳</t> that lets you switch between five translation levels.'],
  ['半分', '原文ベース、語句の半分を訳語に', 'A <t>ブラウザ拡張機能</t> for <t>オンデバイス翻訳</t> that lets you switch between five <t>翻訳レベル</t>.'],
  ['逆半分', '訳文ベース、語句の半分を原文のまま', '5段階の<o>translation levels</o>を切り替えられる、<o>on-device</o>の<o>browser extension</o>。'],
  ['ほぼ訳', '訳文ベース、語句 25% を原文のまま', '5段階の翻訳レベルを切り替えられる、オンデバイスの<o>browser extension</o>。'],
  ['全訳', '全文翻訳', '5段階の翻訳レベルを切り替えられる、オンデバイス翻訳のブラウザ拡張機能。'],
];

let st: State = { on: false, level: 3, tgt: 'ja' };
const btns = LEVELS.map(([name], i) => {
  const b = document.createElement('button');
  b.innerHTML = `<b>${i + 1}</b><small>${name}</small>`;
  b.onclick = () => ((st.level = i + 1), save());
  $('lv').append(b);
  return b;
});

function show() {
  on.checked = st.on;
  tgt.value = st.tgt;
  $('app').classList.toggle('off', !st.on);
  btns.forEach((b, i) => b.classList.toggle('sel', i + 1 === st.level));
  const [, desc, ex] = LEVELS[st.level - 1];
  $('desc').textContent = `Lv${st.level}: ${desc}`;
  $('sample').innerHTML = '例: ' + ex.replace(/<(t|o)>/g, '<mark class="$1">').replace(/<\/[to]>/g, '</mark>');
}
const save = () => (show(), chrome.storage.local.set(st));
chrome.storage.local.get(st).then((r) => ((st = r as State), show(), refresh()));
chrome.storage.onChanged.addListener(() => chrome.storage.local.get(st).then((r) => ((st = r as State), show())));
on.onchange = () => {
  st.on = on.checked;
  if (st.on) chrome.runtime.sendMessage({ type: 'init' });
  save();
};
tgt.onchange = () => ((st.tgt = tgt.value), save());

const set = (id: string, text: string, cls = '') => Object.assign($(id), { textContent: text, className: `v ${cls}` });

async function refresh() {
  const s: Status | null = await chrome.runtime.sendMessage({ type: 'status' }).catch(() => null);
  if (!s) set('model', st.on ? '起動中…' : '停止中（ONにすると起動）');
  else if (s.phase === 'download') set('model', `ダウンロード中 ${s.pct ?? '…'}%（初回のみ 573MB）`);
  else if (s.phase === 'load') set('model', '読み込み中…');
  else if (s.phase === 'error') set('model', `エラー: ${s.err}`, 'err');
  else {
    const busy = s.running + s.queued ? ` · 処理中 ${s.running + s.queued}件` : '';
    const speed = s.tps ? ` · ${s.tps.toFixed(0)} tok/s` : '';
    if (s.gpu) set('model', `● 準備完了 · GPU (WebGPU)${speed}${busy}`, 'ok');
    else set('model', `⚠ GPU が使えず CPU で実行中（非常に遅い）: ${s.why}。Chrome を再起動するか chrome://gpu の WebGPU を確認${speed}${busy}`, 'err');
  }

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  let p = tab?.id && (await chrome.tabs.sendMessage(tab.id, { type: 'progress' }).catch(() => null));
  // No content script: the tab predates the extension (install/reload). Add one; refused = can't run here.
  if (!p && tab?.id && !injected.has(tab.id)) {
    injected.set(tab.id, await chrome.runtime.sendMessage({ type: 'inject', tab: tab.id }).catch(() => false));
    p = await chrome.tabs.sendMessage(tab.id, { type: 'progress' }).catch(() => null);
  }
  let frac = 0;
  if (!p) set('page', tab?.id && injected.get(tab.id) ? '準備中…' : 'このページでは使えません（Chrome の内部ページなど）');
  else if (!st.on) set('page', 'OFF');
  else {
    const total = p.done + p.failed + p.pending;
    const sec = `${(p.ms / 1000).toFixed(1)}秒`;
    const fail = p.failed ? ` · ${p.failed}件失敗` : '';
    frac = total ? p.done / total : 0;
    if (p.pending) set('page', `翻訳中… ${p.done} / ${total} 段落 · ${sec}`);
    else if (total) set('page', `✓ 完了 ${p.done}段落 · ${sec}${fail}`, p.failed && !p.done ? 'err' : 'ok'), (frac = 1);
    else set('page', '翻訳する段落なし（スクロールすると続きを翻訳）');
  }
  $('pbar').style.width = `${frac * 100}%`;
}
const injected = new Map<number, boolean>();
setInterval(refresh, 400);
