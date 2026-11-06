# Third-party notices

## llama.cpp / ggml — MIT License

Parts of this extension are derived from [llama.cpp](https://github.com/ggml-org/llama.cpp)
(Copyright (c) 2023-2026 The ggml authors), used under the MIT License:

- `engine/tokenizer.ts`: a port of the PLaMo 3 tokenizer in `src/llama-vocab.cpp`.
- `engine/wgsl/*.wgsl` and `engine/kernels/*`: the Q4_K / Q6_K / q8_1 block layouts and
  dequantization math follow ggml (`ggml-quants.c`, ggml-webgpu shaders).
- `engine/gguf.ts`: reads the GGUF file format defined by ggml.

The full license text is in [licenses/llama.cpp-MIT.txt](licenses/llama.cpp-MIT.txt).

## PLaMo 3 Translate 0.8B — PLaMo Community License

**Built with PLaMo.**

The translation model, [pfnet/plamo-3-translate-0.8b-GGUF](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF)
by Preferred Networks, Inc., is not bundled with this extension. It is downloaded from Hugging Face
on first use and is subject to the PLaMo Community License Agreement:
[English](licenses/PLaMo-Community-License-en.txt) / [日本語](licenses/PLaMo-Community-License-ja.txt).

Translations produced by the extension are output of the PLaMo model.
