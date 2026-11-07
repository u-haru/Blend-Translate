# Blend Translate

English | [日本語](README.ja.md)

A browser extension for language learners. It mixes a web page's original text with its translation, so you can read in a language you are learning with as much help as you need.

Translation runs entirely on your device. The extension runs the [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) model on your GPU through WebGPU, so page text is never sent to a server.

Works in Chrome and Firefox.

## Mixing levels

You choose how much of the text is translated, from a few phrases to all of it. For example, reading a Japanese page with English as the target language (**bold** = translated):

| Level | What you see | Example |
|---|---|---|
| 1 | Original text with its most difficult 25% of phrases translated | 5段階の翻訳レベルを切り替えられる、**on-device translation**のブラウザ拡張機能。 |
| 2 | Original text with half of its phrases translated | 5段階の**translation levels**を切り替えられる、**on-device translation**の**browser extension**。 |
| 3 | Translation with half of its phrases left in the original language | **A** ブラウザ拡張機能 **for** オンデバイス翻訳 **that lets you switch between five** 翻訳レベル**.** |
| 4 | Translation with 25% of its phrases left in the original language | **A browser extension for** オンデバイス翻訳 **that lets you switch between five translation levels.** |
| 5 | Full translation | **A browser extension for on-device translation that lets you switch between five translation levels.** |

Lower levels show more of the page's language, and higher levels show more of the target language. If you are learning the target language, start at a low level and raise it as you improve. If you are learning the page's language, start at a high level and lower it.

## Features

- **Private.** No server, no translation API, no account, no analytics. The only network request is the one-time model download from Hugging Face. See [PRIVACY.md](PRIVACY.md).
- **Original text on hover.** Hover over a highlighted phrase to see how it was written on the original page.
- **Keeps the page working.** Links stay clickable after translation. Only body text is translated; menus, buttons, file names, and other interface text are left alone.
- **Translates what you are looking at.** Paragraphs are translated as they scroll into view, including content added to the page later.
- **Translator window.** Type or paste any text and it is translated as you type, like a translation website, at any of the five levels. Open it from the popup or with Alt+Shift+T; it closes when you click elsewhere and keeps your text for next time.
- **Target languages:** Japanese, Easy Japanese (やさしい日本語), English, Simplified Chinese, Korean, French, German, and Spanish. The source language is detected from the page.

## Web version

The translator also runs as a web page, with no extension: [u-haru.github.io/Blend-Translate](https://u-haru.github.io/Blend-Translate/). It works the same way (the model runs in your browser, and nothing you type is sent anywhere); the model is downloaded (573 MB) only after you press the download button, and then stays in the browser's storage for that site.

## Requirements

- Chrome, or Firefox 142 or later.
- WebGPU. The extension does not run the model on the CPU, so it does not work in a browser without WebGPU.
- About 600 MB of free disk space for the model.

## Installation

The extension is not yet on the Chrome Web Store or Firefox Add-ons. Install it manually:

1. Download `blend-translate-chrome-<version>.zip` or `blend-translate-firefox-<version>.zip` from [Releases](https://github.com/u-haru/Blend-Translate/releases) and unzip it, or [build it from source](#building-from-source).
2. Load it into your browser:
   - **Chrome:** open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked**, and select the unzipped folder.
   - **Firefox:** open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on…**, and select `manifest.json` in the unzipped folder. Firefox removes temporary add-ons when it closes; a permanent install requires an add-on signed by Mozilla.

## How to use

1. Click the Blend Translate icon in the toolbar to open the popup.
2. Turn translation on, and choose a level and a target language. Changes apply to the current page right away.
3. The first time you turn translation on, the extension downloads the model (about 570 MB) and saves it in the browser's storage. After that, it loads from storage, which takes a few seconds in Chrome and about 13 seconds in Firefox.

The popup shows the model's status (downloading, loading, ready) and the translation progress of the current page. A small indicator in the bottom-right corner of the page shows progress while the page is being translated.

To restore the original page, turn translation off.

## Limitations

- At levels 3–5, formatted text such as links is rebuilt from copies of the original elements. Links and their attributes are kept, but icons or images inside them and scripts attached to them are not. Turning translation off restores the original elements.
- Tabs that you are not viewing are translated when you switch to them.
- Firefox is slower than Chrome. It takes at least about 100 ms to return each result from the GPU, so translating a page takes several times longer. For example, on a PC with an RTX 5090, translating the visible part of a Wikipedia article at level 3 takes about 1.6 s in Firefox and 0.3 s in Chrome.

## Building from source

Requires [Bun](https://bun.sh/).

```sh
bun install
bun run build    # outputs dist/chrome, dist/firefox and dist/pages (the web version)
```

The Chrome and Firefox builds contain the same code. Each build contains only the manifest keys and files that its browser uses. Load the output folders as described in [Installation](#installation).

Automated browsers cannot open the popup. For automated testing, `OUTDIR=dist-test PLAMO_TEST_LEVEL=3 bun build.ts` creates a test build in which translation is already on at level 3.

### Tests

```sh
bunx tsc --noEmit                    # type check
bun engine/test/prompt.test.ts       # prompt escaping; needs nothing else
```

The other tests check the engine against native llama.cpp and need the model file in `.native/`: the tokenizer and the CPU reference run with Bun, and the GPU kernels and the full engine run in Chrome. See [engine/SPEC.md](engine/SPEC.md#tests) for how to run them.

### How it works

The extension does not use llama.cpp or WebAssembly. It has its own inference engine in [`engine/`](engine/), written in TypeScript and WGSL compute shaders. On the reference prompts, it produces exactly the same tokens as native llama.cpp. On a PC with an RTX 5090, in Chrome, it generates about 450 tokens per second for one translation, and about 1,000 tokens per second in total for six translations at once.

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the content script, model host, and engine fit together.
- [engine/SPEC.md](engine/SPEC.md): the model math and the GPU conventions the engine follows.

## License

- The translation model, PLaMo 3 Translate 0.8B, is distributed under the [PLaMo Community License](licenses/PLaMo-Community-License-en.txt). It is not bundled with the extension; it is downloaded from Hugging Face on first use. **Built with PLaMo.**
- The engine includes code ported from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details. These notices are also included in the extension package.
