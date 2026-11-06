# Blend Translate

A Chrome and Firefox MV3 extension for language learning that translates entirely in the browser. [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) (Q4_K_M, 573MB) runs locally on WebGPU in the project's own engine (`engine/`: WGSL kernels, no llama.cpp or WASM). No server is used.

| Lv | Display | Example |
|----|------|----|
| 1 | Original text; 25% of phrases (hardest first) replaced with translations | A browser extension for 〔オンデバイス翻訳〕 that … |
| 2 | Original text; half of phrases replaced with translations | A 〔ブラウザ拡張機能〕 for 〔オンデバイス翻訳〕 that allows you to toggle between 〔5種類の翻訳〕 levels. |
| 3 | Translation; half of phrases translated back into the source language | 5段階の 〔translation level〕 を切り替えられる、〔on the device〕 での 〔translation browser extension〕。 |
| 4 | Translation; 25% of phrases translated back into the source language | … デバイス上での 〔translation browser extension〕。 |
| 5 | Full translation | 5段階の翻訳レベルを切り替えられる、デバイス上での翻訳用ブラウザ拡張機能。 |

Use the popup in the top-right toolbar to toggle translation on/off, change the level (with an example of each), and pick the target language. Changes apply to the page immediately. The popup shows the model state (download % / loading / ready, tokens/s) and this page's progress; a pill in the bottom-right corner of the page shows "翻訳中… 3 / 12 段落" while working and "✓ 翻訳完了" when done. Only paragraphs on screen (and content added later) are translated. Hover a highlighted phrase to see the original. Only prose is translated; menus, buttons, file names and other UI are left alone.

## Build

```sh
bun install
bun run build    # → dist/chrome, dist/firefox
```

The same code is built twice, each with only the manifest keys and files its browser uses (Firefox warns about Chrome's `offscreen` permission, for example):

- Chrome: open `chrome://extensions`, turn on Developer mode, click "Load unpacked", and select `dist/chrome/`
- Firefox (142+): open `about:debugging#/runtime/this-firefox`, click "Load Temporary Add-on…", and select `dist/firefox/manifest.json` (temporary add-ons are removed when Firefox closes; a permanent install needs the add-on signed by Mozilla)

The first time translation is turned on, the model is downloaded from HF and cached in OPFS.

`OUTDIR=dist-test PLAMO_TEST_LEVEL=3 bun build.ts` makes a test build that starts with translation on at that level (automated browsers can't open the popup).

## Structure

- `src/content.ts` — splits text into sentences and phrases (Intl.Segmenter), assembles each level, rewrites the DOM, shows progress
  - Every sentence is its own request (they are decoded together); a sentence's phrases go as one newline-joined request with the sentence as context (Lv1 and Lv2, and Lv3 and Lv4, share that request)
  - Lv3–5 send each sentence with its inline elements as numbered tags (`<a id=1>…</a>`, also b/strong/em/code…). The model keeps the tags and moves them with the words they wrap, and the translation is rebuilt from shallow clones of the originals, so links stay links. If the tags come back broken, the paragraph falls back to plain text
  - Lv3–4 show the plain translation first, then mark the back-translated phrases
  - Lv1–2 only wrap text nodes, so links and formatting are kept. OFF restores the original nodes themselves
- `src/host.ts` — the model host: downloads the GGUF from a pinned Hugging Face revision, checks its size and SHA-256 while streaming it into OPFS (`sha256.ts`), and runs the engine. A failed load is retried on the next request after a backoff (5 s doubling to 5 min) or at once from the popup, and an interrupted download resumes with an HTTP Range request; keeps a bounded queue (newest request first; a tab's waiting work is dropped when its settings change or it closes) and warms the engine up so shader pipelines are compiled before the first page
- `src/prompt.ts` — the PFML prompt. Page text is defused so it can never become a special token (the tokenizer matches them even with parse_special off); `bun engine/test/prompt.test.ts` checks every special token
- `src/i18n.ts`, `src/_locales/{en,ja}` — UI strings (browser UI language, English otherwise)
- `src/background.ts` — background logic for both browsers: starts the host on the first `init` (and at browser start when translation is on), injects the content script into tabs that were open before an install/update
  - Chrome: `sw.ts` (service worker, no DOM) hosts the model in an offscreen document (`offscreen.ts`)
  - Firefox: `bg.ts` is a background page (`background.scripts`, set by build.ts in the Firefox manifest) and hosts the model itself
- `src/popup.*` — on/off, level, and target-language UI
- `engine/` — the inference engine; `engine/SPEC.md` is the model math and the GPU conventions
  - `engine.ts` — greedy generation for up to 16 sequences at once. A submit runs the newest token of every generating sequence plus prompt tokens of new requests (up to 64 rows) through the 16 layers; sequences that get logits keep generating on the GPU for a few more steps (each step's argmax feeds the next step's embedding lookup). Submits are pipelined: the next one takes its tokens from the previous one's argmax on the GPU, and new requests join the next submit as soon as a slot is free, so neither the readback latency (`mapAsync`: ~3ms in Chrome, ~100ms in Firefox) nor arriving requests make the GPU wait
  - `model.ts` — GGUF → GPU buffers; `tokenizer.ts` — port of llama.cpp's PLaMo 3 tokenizer
  - `kernels/*.ts` + `wgsl/*.wgsl` — Q4_K/Q6_K matrix × 1–8 columns (`mul_mat_vec_k`, with an int8 `dot4I8Packed` path), attention with the 2048-token sliding window and KV cache writes, RMSNorm (+ fused residual), RoPE with YaRN, SwiGLU, embedding lookup, argmax. Core WebGPU only (no f16, no subgroups, default limits), so it can run on phones
  - `test/` — `DATA=.native bun engine/test/serve.ts` serves test pages (`kernels`, `attention`, `matvec`, `engine`) that check each kernel against a CPU computation and the whole engine against native llama.cpp's greedy output; `node engine/test/run.mjs <url>` runs a page in Chrome. `bun engine/test/{tokenizer,ref,prompt}.test.ts` run without a browser. The server listens on localhost only; `HOST=0.0.0.0` to test from a phone
  - `ref/` — CPU reference forward pass in TypeScript; `native/ref-dump.cpp` — native llama.cpp reference dumps (`scripts/build-native-ref.sh` builds it in Docker into `.native/`)

## Limitations

- At Lv3–5, inline elements are recreated as shallow clones: href and other attributes are kept, but listeners attached to the original element and children of the element (icons, images) are not. Everything is restored on OFF
- Background tabs are translated once they are shown
- Needs WebGPU; there is no CPU fallback
- Firefox is slower: its GPU work is as fast as Chrome's, but it reports finished work on a ~100ms tick, so every request takes at least ~100ms (6 requests at once ~215 tok/s against ~1000 in Chrome). The visible part of a Wikipedia article at Lv3 takes ~1.6s instead of ~0.33s, and loading the cached model ~13s instead of ~2.5s
- Speed (RTX 5090, Chrome 157): a single request ~450 tok/s, 6 at once ~1000 tok/s total; ready to translate ~2.4s after the offscreen document starts. Greedy output is token-for-token the same as native llama.cpp on the reference prompts

## ライセンス・プライバシー

- 翻訳モデル: PLaMo 3 Translate 0.8B（PLaMo Community License、**Built with PLaMo**）。拡張には同梱せず、初回に Hugging Face から取得する。
- 第三者ライセンス（llama.cpp / ggml の MIT ほか）: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。`licenses/` と一緒に `dist/chrome`・`dist/firefox` にも同梱される。
- プライバシーポリシー: [PRIVACY.md](PRIVACY.md)
