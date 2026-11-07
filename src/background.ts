// Background logic shared by Chrome's service worker (sw.ts) and Firefox's background page (bg.ts).
// `ensureHost` gets the model host running: Chrome creates the offscreen document, Firefox starts
// it in the background page itself (Firefox has no chrome.offscreen, but its background page has a
// DOM and WebGPU). `dropTab` discards a closed tab's waiting translations in the host.
export function setupBackground(ensureHost: () => Promise<void>, dropTab: (tab: number) => void) {
  chrome.runtime.onMessage.addListener((msg, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    // only the popup (an extension page, not a content script; it may be open in a tab) may inject
    if (msg.type === 'openTranslator') return openTranslator().then(() => reply(true), (e) => (console.error(e), reply(false))), true;
    if (msg.type === 'inject') return sender.url?.startsWith(chrome.runtime.getURL('')) && typeof msg.tab === 'number' ? (inject(msg.tab).then(reply), true) : false;
    if (msg.type !== 'init') return;
    ensureHost().then(() => reply(true));
    return true;
  });

  // After install/update/reload, tabs that are already open have no (working) content script:
  // inject one. It takes over from the stale copy (see content.ts). Tab URLs aren't visible without
  // the "tabs" permission, so just try every tab; chrome:// pages etc. refuse.
  const inject = (tabId: number) =>
    chrome.scripting
      .insertCSS({ target: { tabId }, files: ['content.css'] })
      .then(() => chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] }))
      .then(() => true, () => false);
  // Runs whenever the background starts (always after an install/update/reload); tabs that answer
  // are skipped.
  (async () => {
    for (const { id, discarded } of await chrome.tabs.query({}))
      if (id && !discarded) chrome.tabs.sendMessage(id, { type: 'progress' }).catch(() => inject(id));
  })();

  chrome.tabs.onRemoved.addListener((tab) => dropTab(tab));

  // The translator window (translate.html), from the popup's button or the keyboard shortcut. One
  // at a time: an open one is brought to the front.
  const openTranslator = async () => {
    const { translatorWin } = await chrome.storage.session.get('translatorWin');
    if (typeof translatorWin === 'number' && (await chrome.windows.update(translatorWin, { focused: true }).then(() => true, () => false))) return;
    const w = await chrome.windows.create({ url: chrome.runtime.getURL('translate.html'), type: 'popup', width: 900, height: 560 });
    await chrome.storage.session.set({ translatorWin: w?.id });
  };
  chrome.commands.onCommand.addListener((cmd) => void (cmd === 'open-translator' && openTranslator()));

  // Load the model at browser start when translation is on, so the first page doesn't wait for it.
  chrome.runtime.onStartup.addListener(() =>
    chrome.storage.local.get({ on: false }).then((s) => void (s.on && ensureHost())),
  );
}
