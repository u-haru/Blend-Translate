# Architecture

How the extension and its inference engine fit together. For the model math and GPU conventions, see [engine/SPEC.md](../engine/SPEC.md).

## Source layout

- `src/content.ts` — splits text into sentences and phrases (Intl.Segmenter), assembles each level, rewrites the DOM, shows progress
  - Every sentence is its own request (they are decoded together); a sentence's phrases go as one newline-joined request with the sentence as context (Lv1 and Lv2, and Lv3 and Lv4, share that request)
  - Lv3–5 send each sentence with its inline elements as numbered tags (`<a id=1>…</a>`, also b/strong/em/code…). The model keeps the tags and moves them with the words they wrap, and the translation is rebuilt from shallow clones of the originals, so links stay links. If the tags come back broken, the paragraph falls back to plain text
  - Lv3–4 show the plain translation first, then mark the back-translated phrases
  - Lv1–2 only wrap text nodes, so links and formatting are kept. OFF restores the original nodes themselves
- `src/host.ts` — the model host: downloads the GGUF from a pinned Hugging Face revision, checks its size and SHA-256 while streaming it into OPFS (`sha256.ts`), and runs the engine. A failed load is retried on the next request after a backoff (5 s doubling to 5 min) or at once from the popup, and an interrupted download resumes with an HTTP Range request; keeps a bounded queue (newest request first; a tab's waiting work is dropped when its settings change or it closes) and warms the engine up so shader pipelines are compiled before the first page. It knows nothing of the extension: `host-messages.ts` answers the extension's messages with it (imported by `offscreen.ts` and `bg.ts`), and the web page calls it directly
- `src/prompt.ts` — the PFML prompt. Page text is defused so it can never become a special token (the tokenizer matches them even with parse_special off); `bun engine/test/prompt.test.ts` checks every special token
- `src/i18n.ts`, `src/_locales/{en,ja}` — UI strings (browser UI language, English otherwise)
- `src/background.ts` — background logic for both browsers: starts the host on the first `init` (and at browser start when translation is on), injects the content script into tabs that were open before an install/update
  - Chrome: `sw.ts` (service worker, no DOM) hosts the model in an offscreen document (`offscreen.ts`)
  - Firefox: `bg.ts` is a background page (`background.scripts`, set by build.ts in the Firefox manifest) and hosts the model itself
- `src/popup.*` — on/off, level, and target-language UI
- `src/blend.ts` — the level logic shared by the pages and the translator window: sentence splitting, phrase picking and ranking, phrase translation, and `mixText` (a plain-text paragraph mixed at a level)
- `src/translator.ts` + `src/translate.html` — the translator UI, run by two entry points that supply its backend (requests, model status, saved settings):
  - `src/translate.ts` — the extension's translator window (a popup-type window opened by the background from the popup's button or the Alt+Shift+T command), talking to the host by messages. It closes when it loses focus; the text is kept in `storage.session` and comes back when it is opened again
  - `src/web.ts` — the web page (`dist/pages`, deployed to GitHub Pages by CI from main): the host runs in the page itself. The model is downloaded only after the visitor presses the button, then loads on its own once cached; settings go to `localStorage`, the text to `sessionStorage`. UI strings come from the locale files built into the script (`i18n.ts`), in the browser's language

  Each line of the text box is a paragraph mixed with `mixText`, with its own level, source language (auto: CJK by script, Latin-script languages by common words) and target; finished lines are cached, so an edit only re-translates the lines it changed, and stale queued work is dropped with `reset`
- `engine/` — the inference engine; [`engine/SPEC.md`](../engine/SPEC.md) is the model math and the GPU conventions
  - `engine.ts` — greedy generation for up to 16 sequences at once. A submit runs the newest token of every generating sequence plus prompt tokens of new requests (up to 64 rows) through the 16 layers; sequences that get logits keep generating on the GPU for a few more steps (each step's argmax feeds the next step's embedding lookup). Submits are pipelined: the next one takes its tokens from the previous one's argmax on the GPU, and new requests join the next submit as soon as a slot is free, so neither the readback latency (`mapAsync`: ~3ms in Chrome, ~100ms in Firefox) nor arriving requests make the GPU wait
  - `model.ts` — GGUF → GPU buffers; `tokenizer.ts` — port of llama.cpp's PLaMo 3 tokenizer
  - `kernels/*.ts` + `wgsl/*.wgsl` — Q4_K/Q6_K matrix × 1–8 columns (`mul_mat_vec_k`; the input is read as f32, packed to f16 (core), f16 with f16 math (`shader-f16`), or q8_1 with int8 `dot4I8Packed`, and rows can be summed with subgroup shuffles), attention with the 2048-token sliding window and KV cache writes, RMSNorm (+ fused residual), RoPE with YaRN, SwiGLU, embedding lookup, argmax. Core WebGPU only (no f16, no subgroups, default limits), so it can run on phones. The matvec's built-in shapes were tuned on an RTX 5090, so the engine times the input paths over the model's matrices and the (lanes, rows, subgroups) shapes on the device it runs on (`MatVec.tune`, a few seconds) and keeps only clear wins; the host saves the result in `localStorage` per GPU and browser version, so it runs once
  - `test/` — `DATA=.native bun engine/test/serve.ts` serves test pages (`kernels`, `attention`, `matvec`, `engine`) that check each kernel against a CPU computation and the whole engine against native llama.cpp's greedy output; `node engine/test/run.mjs <url>` runs a page in Chrome. `bun engine/test/{tokenizer,ref,prompt}.test.ts` run without a browser. The server listens on localhost only; `HOST=0.0.0.0` to test from a phone
  - `ref/` — CPU reference forward pass in TypeScript; `native/ref-dump.cpp` — native llama.cpp reference dumps (`scripts/build-native-ref.sh` builds it in Docker into `.native/`)

