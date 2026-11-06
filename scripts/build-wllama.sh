#!/usr/bin/env bash
# Builds wllama from source inside Docker. The npm release (3.8.1) bundles a llama.cpp that
# knows the plamo3 architecture but not its tokenizer; wllama master pins a newer llama.cpp.
# Output: vendor/wllama-wllama-*.tgz (referenced from package.json).
set -euo pipefail
WLLAMA_REF=d275dac17bc7f190161deb24fd834ce03342e2bc  # master 2026-11-05, llama.cpp 5aeac37
DAWN_TAG=v20260317.182325
cd "$(dirname "$0")/.."
export PATH="$PATH:/c/Program Files/Docker/Docker/resources/bin"  # docker-credential-desktop on Windows
mkdir -p vendor
OUT=$(cygpath -w "$PWD/vendor" 2>/dev/null || echo "$PWD/vendor")

PATCHES=$(cygpath -w "$PWD/patches" 2>/dev/null || echo "$PWD/patches")
SHADERS=$(cygpath -w "$PWD/engine/wgsl" 2>/dev/null || echo "$PWD/engine/wgsl")

# patches/: wllama-*.patch apply to wllama, llama.cpp-*.patch to its llama.cpp submodule.
# engine/wgsl/*.wgsl are added to ggml-webgpu's shaders (llama.cpp-webgpu-matvec-k.patch uses them).
MSYS_NO_PATHCONV=1 docker run --rm -v "$OUT:/out" -v "$PATCHES:/patches:ro" -v "$SHADERS:/shaders:ro" emscripten/emsdk:4.0.20 bash -euc "
  git clone -q https://github.com/ngxson/wllama.git /w && cd /w && git checkout -q $WLLAMA_REF
  git submodule update --init --depth 1 -q
  shopt -s nullglob
  for p in /patches/wllama-*.patch; do git apply \$p; done
  for p in /patches/llama.cpp-*.patch; do git -C llama.cpp apply \$p; done
  cp /shaders/*.wgsl llama.cpp/ggml/src/ggml-webgpu/wgsl-shaders/
  mkdir -p build/emdawn && cd build
  curl -sL -o emdawn.zip https://github.com/google/dawn/releases/download/$DAWN_TAG/emdawnwebgpu_pkg-$DAWN_TAG.zip
  python3 -c \"import zipfile; zipfile.ZipFile('emdawn.zip').extractall('emdawn')\"
  emcmake cmake .. -DGGML_WEBGPU=ON -DGGML_WEBGPU_JSPI=ON -DEMDAWNWEBGPU_DIR=/w/build/emdawn/emdawnwebgpu_pkg -DWLLAMA_TEST_BACKEND=OFF > /dev/null
  emmake make wllama -j8 2>&1 | tail -2  # Docker Desktop's default RAM can't take -j\$(nproc)
  cd .. && mkdir -p src/wasm && cp build/wllama.js build/wllama.wasm src/wasm/
  npm ci --no-audit --no-fund > /dev/null
  npm run -s build:glue && npm run -s build:worker
  npx tsup src/index.ts --format cjs,esm --clean > /dev/null
  npm run -s build:typedef && ./scripts/post_build.sh
  rm -f /out/wllama-*.tgz && npm pack -s --ignore-scripts --pack-destination /out
"
ls -la vendor
