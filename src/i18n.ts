// UI strings from _locales/<lang>/messages.json (the browser's UI language; English otherwise).
// The extension gets them from the browser, which reads the locale files only when the extension is
// (re)loaded: a string added since then comes from the copies built into the script, never its key.
// The web page (no extension APIs) uses those copies, in the browser's language.
import en from './_locales/en/messages.json';
import ja from './_locales/ja/messages.json';

type Messages = Record<string, { message: string }>;
const ext = typeof chrome !== 'undefined' && !!chrome.i18n?.getMessage;
const local: Messages[] = /^ja\b/.test(navigator.language) ? [ja, en] : [en];
export const t = (key: string, ...subs: (string | number)[]) =>
  (ext && chrome.i18n.getMessage(key, subs.map(String))) ||
  local.find((m) => m[key])?.[key].message.replace(/\$(\d)/g, (_, n) => String(subs[+n - 1] ?? '')) ||
  key;

// The host's error code or message (see Status in host.ts), for display.
export const errText = (s: { err?: string; why?: string; detail?: string }) =>
  s.err === 'webgpu'
    ? t('errWebgpu', t(s.why === 'noApi' ? 'whyNoApi' : 'whyNoAdapter'))
    : s.err === 'network'
      ? t('errNetwork', s.detail ?? '')
      : s.err === 'verify'
      ? t('errVerify')
      : t('error', s.err ?? '');
