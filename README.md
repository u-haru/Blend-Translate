# PLaMo Mix Translate

A Chrome MV3 extension for language learning that translates entirely in the browser. [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) (Q4_K_M, 573MB) runs locally on WebGPU via wllama (llama.cpp WASM). No server is used.

| Lv | Display | Example |
|----|------|----|
| 1 | Original text; 25% of phrases (hardest first) replaced with translations | A browser extension for 〔オンデバイス翻訳〕 that … |
| 2 | Original text; half of phrases replaced with translations | A 〔ブラウザ拡張機能〕 for 〔オンデバイス翻訳〕 that allows you to toggle between 〔5種類の翻訳〕 levels. |
| 3 | Translation; half of phrases translated back into the source language | 5段階の 〔translation level〕 を切り替えられる、〔on the device〕 での 〔translation browser extension〕。 |
| 4 | Translation; 25% of phrases translated back into the source language | … デバイス上での 〔translation browser extension〕。 |
| 5 | Full translation | 5段階の翻訳レベルを切り替えられる、デバイス上での翻訳用ブラウザ拡張機能。 |

Use the popup in the top-right toolbar to toggle translation on/off, change the level (with an example of each), and pick the target language. Changes apply to the page immediately. The popup shows the model state (download % / loading / ready, WebGPU or CPU, tokens/s) and this page's progress; a pill in the bottom-right corner of the page shows "翻訳中… 3 / 12 段落" while working and "✓ 翻訳完了" when done. Only paragraphs on screen (and content added later) are translated. Hover a highlighted phrase to see the original. Only prose is translated; menus, buttons, file names and other UI are left alone.

## Build

```sh
bash scripts/build-wllama.sh   # first time only: build wllama in Docker → vendor/*.tgz
bun install
bun run build                  # → dist/
```

In Chrome, open `chrome://extensions`, turn on Developer mode, click "Load unpacked", and select `dist/`. The first time translation is turned on, the model is downloaded from HF and cached in OPFS.

Why build wllama yourself: the llama.cpp bundled in the npm release (3.8.1) does not recognize the `plamo3` tokenizer. The build also applies `patches/` (`llama.cpp-*.patch` to its llama.cpp, `wllama-*.patch` to wllama): `llama.cpp-webgpu-fast-encode.patch` caches bind groups across decode steps and uploads kernel params once per batch (halves the CPU time to encode a step); `llama.cpp-webgpu-matvec-8.patch` uses the mat-vec kernels for decode batches of up to 8 rows instead of 4; `llama.cpp-webgpu-matvec-k.patch` routes decode-sized Q4_K/Q6_K matrix-vector products to `engine/wgsl/mul_mat_vec_k.wgsl` (copied in by the build; see below); `wllama-no-prompt-cache.patch` turns off the server's host-side prompt cache, which copied the previous prompt's KV cache to the CPU (one ~3ms readback per layer tensor, ~100ms) every time a slot took a new request. The build needs Docker only because it requires the Emscripten toolchain; the extension itself runs entirely in the browser.

## Structure

- `src/content.ts` — splits text into sentences and phrases (Intl.Segmenter), assembles each level, rewrites the DOM, shows progress
  - Every sentence is its own request (they run in parallel slots); a sentence's phrases go as one newline-joined request with the sentence as context (Lv1 and Lv2, and Lv3 and Lv4, share that request)
  - Lv3–5 send each sentence with its inline elements as numbered tags (`<a id=1>…</a>`, also b/strong/em/code…). The model keeps the tags and moves them with the words they wrap, and the translation is rebuilt from shallow clones of the originals, so links stay links. If the tags come back broken, the paragraph falls back to plain text
  - Lv3–4 show the plain translation first, then mark the back-translated phrases
  - Lv1–2 only wrap text nodes, so links and formatting are kept. OFF restores the original nodes themselves
- `src/offscreen.ts` — caches the GGUF in OPFS and runs inference with wllama (WebGPU). Requests are processed in parallel by continuous batching over 8 llama.cpp slots, in each of 2 independent wllama workers ("engines")
  - 2 engines: much of a decode step is waiting ~3ms for Chrome to return the logits (`mapAsync`) while the GPU idles, and a second engine's step fills that gap; a third adds nothing. Each engine holds its own copy of the model (~0.6GB)
  - 8 slots: with the matvec-8 patch a step for 8 sequences costs little more than for 1 (16 parallel requests ~15% faster than 4 slots × 2 engines). 8 slots in a single engine is slower than 4 × 2. Each slot gets 4096 tokens of context
  - `swa_full: true`: PLaMo 3 uses sliding-window attention, and without it the server snapshots that KV cache to the CPU on every prompt (~100ms per request)
  - `kv_unified: false`: a unified KV pool made parallel decoding much slower
- `src/sw.ts` — creates the offscreen document (also at browser start when translation is on, so the model is ready before the first page)
- `src/popup.*` — on/off, level, and target-language UI
- `build.ts` — MV3 forbids `blob:` workers, so it writes wllama's worker out as a static file
- `engine/` — the start of a hand-written WGSL engine (to replace wllama, and to run on phones)
  - `wgsl/mul_mat_vec_k.wgsl` — Q4_K/Q6_K matrix × 1–8 columns in ggml's block layout. Each thread covers several output rows and keeps per-column sums in named registers. With the `DP4A` define the input is pre-quantized to q8_1 (`wgsl/quantize_q8_1.wgsl`, same math as ggml's) and weights go through `dot4I8Packed`; otherwise f32 input. Core WGSL only (no subgroups, no f16) apart from the `packed_4x8_integer_dot_product` language feature on the DP4A path. Already used inside ggml-webgpu via the patch above
  - `test/` — `bun engine/test/serve.ts` serves a test page (http://localhost:8787/) that checks the kernel against a CPU port of ggml's dequantization on real model weights (fetched from HF and cached) and times it. URL params: `dp4a=1`, `mobile=1` (WebGPU's default limits, no optional features), `fallback=1` (software adapter), `cols`, `lanes`, `rows`, `tensors`, `compile=1` (shader compile times)
- `src/offscreen.ts` warms each engine up with batches of 8, 4 and 2 requests before reporting ready: ggml-webgpu compiles each shader variant on first use (~0.1–0.2s each, not cached by Chrome), which otherwise lands on a page's first parallel batch. Loading takes ~1.1s longer instead

## Limitations

- At Lv3–5, inline elements are recreated as shallow clones: href and other attributes are kept, but listeners attached to the original element and children of the element (icons, images) are not. Everything is restored on OFF
- Background tabs are translated once they are shown
- Chrome only (Firefox lacks `chrome.offscreen`, and WebGPU was too slow there in testing)
- Runs single-threaded on the CPU side (offscreen documents are not cross-origin isolated). Inference itself runs on WebGPU
- Speed (RTX 5090, Chrome 157): one request ~200 tok/s (~5ms per decode step); 16 parallel requests finish in ~0.6s and 32 in ~1.1s (originally ~12ms per step and 4 parallel at most). The visible part of a Wikipedia article takes ~1s at Lv1–3. Per step: ~0.8ms CPU encoding, ~1.6ms GPU work, and ~3ms for Chrome to return the logits via `mapAsync` even for a few bytes, so a single stream can't go much faster; slots and the second engine fill the gaps. History: ggml-webgpu waited on `onSubmittedWorkDone` ~20 times per step (`build.ts` skips those waits, see the comment there) and created ~280 bind groups per step (patched). Sampling on the GPU (`backend_sampling`) was slower: it reads each sequence's token back separately, and every readback costs ~3ms With mul_mat_vec_k the GPU time of a decode step drops from 1.67 to 1.54ms (1 sequence), 2.2 to 1.8ms (4) and 3.6–3.9 to 1.9ms (8); the slow outlier steps the stock 8-row path had are gone, and 64 requests at once finish ~7–10% sooner. Single requests barely change: their steps are dominated by the readback
