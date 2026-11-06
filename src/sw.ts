// Service worker: only keeps the offscreen document (model host) alive.
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.type === 'inject') return inject(msg.tab).then(reply), true;
  if (msg.type !== 'init') return;
  ensureOffscreen().then(() => reply(true));
  return true;
});

let creating: Promise<void> | null = null;
async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  creating ??= chrome.offscreen
    .createDocument({
      url: 'offscreen.html',
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: 'Run the translation model on-device',
    })
    .finally(() => (creating = null));
  await creating;
}

// After install/update/reload, tabs that are already open have no (working) content script:
// inject one. It takes over from the stale copy (see content.ts). Tab URLs aren't visible without
// the "tabs" permission, so just try every tab; chrome:// pages etc. refuse.
const inject = (tabId: number) =>
  chrome.scripting
    .insertCSS({ target: { tabId }, files: ['content.css'] })
    .then(() => chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] }))
    .then(() => true, () => false);
// Runs whenever the worker starts (always after an install/update/reload); tabs that answer are skipped.
(async () => {
  for (const { id, discarded } of await chrome.tabs.query({}))
    if (id && !discarded) chrome.tabs.sendMessage(id, { type: 'progress' }).catch(() => inject(id));
})();

// Load the model at browser start when translation is on, so the first page doesn't wait for it.
chrome.runtime.onStartup.addListener(() =>
  chrome.storage.local.get({ on: false }).then((s) => void (s.on && ensureOffscreen())),
);
