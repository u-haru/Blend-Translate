// The extension's model host answers the content scripts', the popup's and the translator window's
// messages (tr / status / reset / cancel / drop / retry). Imported where the host runs: the offscreen document
// in Chrome (offscreen.ts), the background page in Firefox (bg.ts).
import { cancelJobs, dropTab, hostStatus, startHost, translate } from './host';

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (sender.id !== chrome.runtime.id) return;
  // from an extension page (popup, translator window, background), not a content script
  const ext = !!sender.url?.startsWith(chrome.runtime.getURL(''));
  // the translator window is a tab too; -1 stands for an extension page outside one
  const tab = sender.tab?.id ?? (ext ? -1 : undefined);
  if (msg.type === 'status') {
    const s = hostStatus();
    return s ? (reply(s), false) : false; // not loading yet (Firefox background page before the first init)
  }
  if (msg.type === 'reset') return dropTab(tab), false; // the calling tab's settings changed
  if (msg.type === 'cancel') return tab !== undefined && cancelJobs(tab, msg.keys), false; // scrolled out of view
  if (msg.type === 'drop') return ext && dropTab(msg.tab), false; // tab closed (from the background)
  if (msg.type === 'retry') return ext && startHost(true), false; // the popup's retry button
  if (msg.type !== 'tr') return;
  if (tab === undefined) return reply(null), false;
  translate(msg.text, msg.tgt, msg.ctx, tab).then(reply);
  return true;
});
