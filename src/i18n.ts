// UI strings from _locales/<lang>/messages.json (the browser's UI language; English otherwise).
// The browser reads the locale files only when the extension is (re)loaded: a string added since
// then falls back to the English one built into the script, never to its key.
import en from './_locales/en/messages.json';

const EN = en as Record<string, { message: string }>;
export const t = (key: string, ...subs: (string | number)[]) =>
  chrome.i18n.getMessage(key, subs.map(String)) ||
  EN[key]?.message.replace(/\$(\d)/g, (_, n) => String(subs[+n - 1] ?? '')) ||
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
