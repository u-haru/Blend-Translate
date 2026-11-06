// Chrome: the service worker has no DOM to host the model, so it keeps an offscreen document
// (offscreen.ts) that does.
import { setupBackground } from './background';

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

// the host is in the offscreen document (if it exists yet)
setupBackground(ensureOffscreen, (tab) => void chrome.runtime.sendMessage({ type: 'drop', tab }).catch(() => {}));
