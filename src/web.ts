// The web page (GitHub Pages; built from translate.html into dist/pages): the translator UI with the
// model host running in the page itself, no extension needed. The model is downloaded only after
// the visitor asks for it (573 MB); once it is cached in the site's storage it loads on its own.
import { dropTab, hostStatus, isCached, startHost, translate } from './host';
import { t } from './i18n';
import { translator, type State } from './translator';

const ME = 0; // the page's requests, for dropTab
let allowed = false; // the model is cached, or the visitor asked for the download
const go = () => ((allowed = true), startHost());
const ready = isCached().then((c) => c && go(), () => {});

const KEY = 'blend-translate';
translator({
  tr: async (text, tgt, ctx) => (allowed ? translate(text, tgt, ctx, ME) : null),
  reset: () => dropTab(ME),
  init: () => ready,
  retry: () => startHost(true),
  status: async () => hostStatus(),
  idle: { text: t('webIdle'), button: t('webDownload'), go },
  load: async () => {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? '{}') as Partial<State>;
    // Japanese visitors probably want English and others Japanese (the model's two main languages)
    const st: State = { level: 3, src: '', tgt: /^ja/.test(navigator.language) ? 'en' : 'ja', ...saved };
    return { st, text: sessionStorage.getItem(KEY) ?? '' };
  },
  save: (st) => localStorage.setItem(KEY, JSON.stringify(st)),
  saveText: (text) => sessionStorage.setItem(KEY, text),
  popup: false,
});

// The page's footer (hidden in the extension's window).
const site = document.getElementById('site')!;
site.hidden = false;
site.querySelector<HTMLAnchorElement>('#lic')!.href = t('licensePlamoFile');
