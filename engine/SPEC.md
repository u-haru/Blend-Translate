# Engine spec

A WebGPU engine for PLaMo 3 Translate 0.8B (Q4_K_M GGUF) that runs the extension (it replaced wllama)
and also runs on phones. This file is the contract between the pieces; numbers come from the
GGUF header and llama.cpp at commit 5aeac37 (`src/models/plamo3.cpp`, `llama-model.cpp`,
`llama-context.cpp`, `ggml-cpu/ops.cpp`), which is what the extension runs today.

## Model

| | |
|---|---|
| layers | 16 |
| d_model | 1536 |
| heads (q) | 16, head_dim 128 (q width 2048) |
| kv heads | 1 (MQA), head_dim 128 |
| ffn | 6144 (SwiGLU) |
| vocab | 107520 |
| RMS eps | 1e-6 (`plamo3.attention.layer_norm_rms_epsilon`) |
| BOS | 1, added at the start of every prompt; EOS 1, EOT 16, EOM 2 |

Weights (`blk.N.` prefix; ggml shapes are `[inner, outer]`, i.e. `[K, N]`):

| tensor | shape | type |
|---|---|---|
| token_embd | [1536, 107520] | Q4_K |
| attn_norm, ffn_norm, post_attention_norm, post_ffw_norm | [1536] | F32 |
| attn_qkv | [1536, 2304] | Q6_K (layers 0,1,4,7,10,13,14,15) / Q4_K |
| attn_q_norm, attn_k_norm | [128] | F32 |
| attn_output | [2048, 1536] | Q4_K |
| ffn_up | [1536, 12288] | Q4_K |
| ffn_down | [6144, 1536] | Q6_K (same layers as qkv) / Q4_K |
| output_norm | [1536] | F32 |
| output | [1536, 107520] | Q6_K (135 MB) |

## Forward pass (per token; llama.cpp `llama_model_plamo3::graph`)

```
x = dequant(token_embd[token])                         # [1536]
for layer l in 0..15:
    h   = rmsnorm(x) * attn_norm
    qkv = attn_qkv · h                                 # [2304] = q[2048] | k[128] | v[128]
    q   = rmsnorm_per_head(q, 16 heads of 128) * attn_q_norm
    k   = rmsnorm(k) * attn_k_norm
    q, k = rope_neox(q, k, pos, layer params below)
    a   = attention(q, k, v, scale = 1/sqrt(128))     # [2048]; MQA: all 16 heads use the one k/v
    o   = attn_output · a                              # [1536]
    x   = x + rmsnorm(o) * post_attention_norm
    h   = rmsnorm(x) * ffn_norm
    u   = ffn_up · h                                   # [12288]
    g   = silu(u[0:6144]) * u[6144:12288]              # gate = FIRST half
    f   = ffn_down · g                                 # [1536]
    x   = x + rmsnorm(f) * post_ffw_norm
logits = output · (rmsnorm(x) * output_norm)           # [107520]
next   = argmax(logits)                                # greedy (temperature 0)
```

`rmsnorm(v) = v / sqrt(mean(v²) + eps)`.

Details (all checked against llama.cpp by `engine/test/ref.test.ts`):
- `pos` is the token's position in the sequence, BOS at 0. Only q and k are normed and rotated;
  v is used as it comes out of attn_qkv. The KV cache holds k after norm + RoPE.
- `rmsnorm_per_head`: each 128-slice of q is normed on its own; all heads share the one
  `attn_q_norm` weight [128].
- The post norms (`post_attention_norm`, `post_ffw_norm`) are applied to the block output
  before it is added to the residual stream (sandwich norm); the residual itself is never normed
  in place.
- Embedding rows are rows of token_embd: row `token` holds 1536 values (dequantize just that
  row).
- llama.cpp computes only the last token's rows after layer 15's attention (and only its
  logits); computing every token there gives the same last-token result.

Reference implementation: `engine/ref/forward.ts` (`RefModel` / `RefSeq.forward(tokens, capture)`),
f32 storage with f64 dot products. `capture` names follow llama.cpp's graph (`attn_norm-l`,
`attn_q_norm-l`, `kqv_out-l` = attention before attn_output, `attn_out-l`, `ffn_up-l`,
`ffn_swiglu-l`, `ffn_out-l`, `l_out-l`, `result_norm`, `result_output`, plus `qkv-l`, `q_rope-l`,
`k_rope-l`, `v-l`); `bun engine/ref/dump.ts "<ids>" OUT.json [regex]` dumps them for the last
token. (In llama.cpp's own `acts` dumps for this model, the attn_norm output is named `wqkv-l`
and result_norm / result_output are unnamed `node_N` tensors: the last [1536] and [107520] ones.)

### Attention layers

- `swa(l) = (l % 8) < 7`: layers 7 and 15 attend to the full context, the other 14 use a
  sliding window of 2048: a query at position p sees keys at positions q with `p - q < 2048`
  (and q ≤ p).
- Causal, no other mask. Softmax over the visible keys.
- Scores are `(q · k) / sqrt(128)` with q, k after RoPE. In the full layers both q and k carry
  the YaRN mscale (below), so their scores are effectively multiplied by mscale² ≈ 2.4166; do
  not divide it out.
- In other words, at position p a window layer sees keys `max(0, p - 2047) ..= p` (2048 keys
  once p ≥ 2047), so a ring of 2048 entries indexed `pos % 2048` holds exactly the visible keys
  if the new key is written before attention reads.

### RoPE (NEOX, all 128 dims rotated)

NEOX pairs dimension i with i + 64 (i in 0..63): `(x_i, x_{i+64}) ← (x_i cosθ − x_{i+64} sinθ, x_i sinθ + x_{i+64} cosθ) · mscale`.
θ is computed with ggml's YaRN (`rope_yarn` in ggml-cpu/ops.cpp), for dim pair i0 = 2i:

```
theta_extrap = pos * base^(-2i / 128)
theta_interp = freq_scale * theta_extrap
ramp         = 1 - clamp((i0/2 - corr_lo) / max(0.001, corr_hi - corr_lo), 0, 1)
mix          = ramp * ext_factor
theta        = theta_interp * (1 - mix) + theta_extrap * mix
mscale       = attn_factor * (1 + 0.1 * ln(1 / freq_scale))      # only when ext_factor != 0
corr_dim(r)  = 128 * ln(n_ctx_orig / (r * 2π)) / (2 * ln(base))
corr_lo      = max(0, floor(corr_dim(beta_fast)))
corr_hi      = min(127, ceil(corr_dim(beta_slow)))
```

| layers | base | freq_scale | ext_factor | attn_factor | n_ctx_orig | beta_fast / slow |
|---|---|---|---|---|---|---|
| full (7, 15) | 1e6 | 1/256 | 1 | 1 | 4096 | 32 / 1 |
| window (others) | 1e4 | 1 | 1 (no effect: interp == extrap, mscale 1) | 1 | 4096 | 32 / 1 |

(`attn_factor` 1 = llama.cpp's get_mscale(256)·1/(1+0.1·ln256); ggml then multiplies
1+0.1·ln(1/freq_scale) back in, so full layers rotate with mscale = 1 + 0.1·ln 256 ≈ 1.5545.
`yarn_truncate` in the GGUF is not read by this llama.cpp: corr dims are floored/ceiled.)

Resulting numbers:
- full layers: corr_dim(32) = 13.96, corr_dim(1) = 30.02, so **corr_lo = 13, corr_hi = 31**.
  Pairs i ≤ 13: θ = pos·1e6^(-i/64) (unscaled); i ≥ 31: θ = pos·1e6^(-i/64)/256; in between
  ramp = 1 − (i − 13)/18. Every pair (all 64) is multiplied by mscale = 1.5545177 (cos and sin).
- window layers: θ = pos·1e4^(-i/64), mscale 1 (plain NEOX RoPE; corr dims 20 / 46 are irrelevant
  because freq_scale = 1).
- `i0/2` in ggml is integer division of the even index i0, i.e. the pair index i.
- ggml builds θ in f32 iteratively (`theta *= theta_scale`, theta_scale = powf(base, -2/128));
  computing `pos * base^(-2i/128)` directly in f32 or f64 differs only by rounding.
The CPU reference (`engine/ref/`) is the arbiter: if it disagrees with native llama.cpp, fix this file.

### Prompt format

The extension builds PFML prompts with special tokens (`<|plamo:tag|>`, `<|plamo:msg|>`,
`<|plamo:key|>`, `<|plamo:val|>`, …; see `src/offscreen.ts` `prompt()`); they must be tokenized
as special tokens (llama.cpp `parse_special = true`), and BOS prepended. Generation stops at
EOS/EOT/EOM or max_tokens.

## GPU conventions

- Core WebGPU only: no `shader-f16`, no subgroups, default limits must suffice
  (`maxStorageBufferBindingSize` 128 MiB, 16 KiB workgroup memory, 256 invocations,
  `maxStorageBuffersPerShaderStage` 8). The WGSL language feature
  `packed_4x8_integer_dot_product` is allowed (available in Chrome everywhere, incl. SwiftShader).
  `shader-f16` and `subgroups` are requested where the adapter has them and used only by optional
  variants; every device keeps a core-only path. With `shader-f16`: the matvec's f16 math (with
  the 0x6400 exponent trick to turn quant values into halves), q·k in f16 in attention, and, on
  the f16 matmul paths, f16 activations for the matmul inputs (rms_norm / add_rms_norm / swiglu /
  attention write them directly, so no pack pass runs). With `subgroups` (once the tuner has
  checked that a row's consecutive invocations share a subgroup): matvec row sums, the norms' row
  sums (subgroups of at most 32) and attention's per-head tile max.
- Storage bindings are `read_write` even when only read (a buffer may be bound twice in one
  dispatch at different ranges; WebGPU forbids read-only + writable bindings of one buffer).
- Activations are f32, token-major: a batch of n tokens of width d is `n * d` floats, token t at
  `t * d`. Kernels take offsets/strides (in elements) so they can read slices such as q/k/v out
  of the qkv buffer without copies.
- KV cache: f16 values packed two per u32 (`pack2x16float`), per layer and per sequence slot:
  window layers keep a ring of 2048 positions (index `pos % 2048`), full layers keep
  `ctx` positions (configurable, default 4096). Layout per (layer, slot): `[position][128]`.
- Weights stay in ggml's block layout (Q4_K 144-byte blocks, Q6_K 210-byte blocks). Matrices
  larger than the binding limit (only `output`) are bound in row chunks.
- Matrix × vector for 1..8 tokens: `wgsl/mul_mat_vec_k.wgsl` (see its header; f32, f16 or q8_1
  input). More tokens run as groups of 8 in one dispatch (workgroup_id.z = group), after one
  conversion pass over all of them; that pass also computes SwiGLU for ffn_down where it exists.
- q_norm / k_norm, RoPE and the K/V cache writes of a layer run as one pass: `wgsl/qk_rope_kv.wgsl`.
- Matrix × many tokens (prompts): `wgsl/mul_mat_k.wgsl`, a tiled GEMM (64 rows × 32 tokens per
  workgroup, or 64 with f16 math) that dequantizes each weight once per tile (f32 or, with
  `shader-f16`, f16 math). Its workgroup memory is written only as whole vec4s by one thread
  each: per-component writes to a shared vec4 race on Metal. `Gemm.tune` picks the variant and
  the token count from which it beats the matvec (never on some GPUs) and keeps what it measured
  in the tuning (`gemmLog`).
- Prompt prefix reuse: a new request starts after the longest prompt prefix whose K/V rows some
  slot's cache still holds (in place, or copied between slots through a staging buffer at the
  start of the next submit). The last prompt token is always computed; a slot whose sequence went
  past the window ring is not used (its early rows were overwritten).
- Shaders use ggml's preprocessor subset: `#ifdef/#ifndef/#else/#endif` and `NAME=value`
  defines (see `kernels/common.ts`).

## Kernel modules

Each kernel lives in `engine/wgsl/<name>.wgsl` with a TypeScript wrapper in
`engine/kernels/<name>.ts`:

```ts
export class Foo {
  constructor(device: GPUDevice /*, compile-time options */);
  // records one dispatch (or a few) into an open compute pass; no submits, no awaits
  encode(pass: GPUComputePassEncoder, args: { /* buffers, offsets, sizes, params */ }): void;
}
```

- Pipelines are created in the constructor (or lazily once, cached); bind groups are cached by
  the buffers they bind (decode steps reuse the same buffers every step).
- Per-dispatch scalars go in a small uniform buffer owned by the wrapper; write it with
  `queue.writeBuffer` before encoding, and when one wrapper is encoded several times in a pass
  with different scalars, give each use its own uniform slot (`encode` takes a slot index or
  the wrapper allocates per call site).

## Tests

`bun engine/test/serve.ts` (PORT=8787 default; DATA=dir holding `model.gguf`) serves:
- `/<name>.html` from `engine/test/`, `/<name>.js` = `engine/test/<name>.ts` bundled on every
  request (no restart needed after edits), `/wgsl/*` from `engine/wgsl/`
- `/meta` (GGUF tensor table + metadata), `/tensor/<name>` (raw tensor bytes),
  `/model.gguf` (whole file)

A page reports by setting `window.__result` (JSON-serializable). Every kernel test checks
against a CPU computation and should also pass with `?mobile=1` (default limits, no features).

`node engine/test/run.mjs "<url>" [--mobile] [--fallback] [--profile DIR] [--shot FILE]` opens a
page in Chrome (via puppeteer-core) and prints `window.__result`. Concurrent runs need separate
`--profile` dirs and separate server ports.

## Native reference (ground truth)

`.native/ref-dump` is native llama.cpp (CPU) at the same commit, built by
`scripts/build-native-ref.sh`; `.native/model.gguf` is the model. Run in Docker (only folders
under the workspace can be mounted):

```sh
export PATH="$PATH:/c/Program Files/Docker/Docker/resources/bin"
N=$(cygpath -w "$PWD/.native")
MSYS_NO_PATHCONV=1 docker run --rm -v "$N:/n" emscripten/emsdk:4.0.20 /n/ref-dump /n/model.gguf <mode> ...
```

Modes (input files: one text per line, `\n`/`\`/`\t` escaped; put them under `.native/` and
use `/n/...` paths):
- `tok IN OUT` — token ids per line (no BOS, special tokens parsed)
- `gen IN OUT STEPS` — per prompt: ids incl. BOS, then greedy steps with the top-8 logits
- `acts IN OUTDIR REGEX` — first prompt only; graph tensors named like `attn_norm-0`,
  `attn_q_norm-0`, `attn_out-0`, `ffn_out-0`, `l_out-0`, `result_norm`, `result_output`
  (f32 contiguous ones matching REGEX, all prompt tokens) as raw f32 + `index.json` with ggml
  shapes `[ne0, ne1, ne2, ne3]`
- `pieces OUT` — the bytes of every token (special tokens included)

Note: llama.cpp's CPU matmuls quantize activations to 8 bits, so its logits differ from an exact
f32/f64 computation in the 2nd–3rd significant digit; compare argmax and top-k ordering, not exact
values.
