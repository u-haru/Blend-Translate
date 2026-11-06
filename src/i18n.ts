// UI strings from _locales/<lang>/messages.json (the browser's UI language; English otherwise).
export const t = (key: string, ...subs: (string | number)[]) => chrome.i18n.getMessage(key, subs.map(String)) || key;

// The host's error code or message (see Status in host.ts), for display.
export const errText = (s: { err?: string; why?: string; detail?: string }) =>
  s.err === 'webgpu'
    ? t('errWebgpu', t(s.why === 'noApi' ? 'whyNoApi' : 'whyNoAdapter'))
    : s.err === 'network'
      ? t('errNetwork', s.detail ?? '')
      : s.err === 'verify'
      ? t('errVerify')
      : t('error', s.err ?? '');
