# Privacy Policy — PLaMo Mix Translate

_Last updated: 2026-11-06_

**PLaMo Mix Translate does not collect, store on any server, or share any personal data.**

## What the extension processes

- **Web page text.** The text of pages you visit while translation is on is read by the extension's
  content script and translated by a model running **inside your browser** (WebGPU). The text never
  leaves your device; there is no server or translation API.
- **Settings.** Your on/off switch, mixing level and target language are kept in the browser's
  local extension storage (`chrome.storage.local`) and are not synced or sent anywhere.

## Network access

The only network request the extension makes is downloading the translation model file
(about 570 MB) from Hugging Face (`huggingface.co`) the first time it is needed. It is then cached
in the browser's private storage (Origin Private File System) for later use. As with any download,
Hugging Face receives your IP address and standard request headers; see the
[Hugging Face privacy policy](https://huggingface.co/privacy). No page content or other data is
included in that request.

## Permissions

- `<all_urls>` host access and `scripting`: to read and replace text on the pages you translate.
- `storage`: to remember your settings.
- `offscreen` (Chrome): to run the model in a background document.

## No tracking

There is no analytics, advertising, telemetry or remote code. To remove all data, uninstall the
extension; this deletes its settings and the cached model.

## Contact

Questions: open an issue in this repository.
