// The extension's translator window (translate.html): the translator UI with the model host behind
// messages. Opened from the popup or the keyboard shortcut (see background.ts); it closes when it
// loses focus, and the text comes back when it is opened again.
import { translator } from './translator';

const send = (msg: object) => chrome.runtime.sendMessage(msg);

translator({
  tr: (text, tgt, ctx) => send({ type: 'tr', text, tgt, ctx }).then((r) => r ?? null, () => null),
  reset: () => void send({ type: 'reset' }).catch(() => {}),
  init: () => send({ type: 'init' }),
  retry: () => void send({ type: 'retry' }).catch(() => {}),
  status: () => send({ type: 'status' }).then((s) => s ?? null),
  // its own settings, apart from the pages' ones (they start as those)
  load: async () => {
    const s = await chrome.storage.local.get({ level: 3, tgt: 'ja', winLevel: 0, winSrc: '', winTgt: '' });
    const w = await chrome.storage.session.get({ winText: '' }).catch(() => ({ winText: '' }));
    return {
      st: { level: (s.winLevel || s.level) as number, src: s.winSrc as string, tgt: (s.winTgt || s.tgt) as string },
      text: w.winText as string,
    };
  },
  save: (st) => void chrome.storage.local.set({ winLevel: st.level, winSrc: st.src, winTgt: st.tgt }),
  saveText: (text) => void chrome.storage.session.set({ winText: text }).catch(() => {}),
  popup: true,
});
