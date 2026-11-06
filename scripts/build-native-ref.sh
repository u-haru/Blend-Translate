#!/usr/bin/env bash
# Builds engine/native/ref-dump (native llama.cpp, CPU, same commit as the extension's wllama) in
# Docker (the emsdk image build-wllama.sh already uses; it has gcc and cmake) -> .native/ref-dump.
# Run it with:
#   MSYS_NO_PATHCONV=1 docker run --rm -v "$(cygpath -w "$PWD/.native"):/n" emscripten/emsdk:4.0.20@sha256:460fff8f8ac87e11b16447fbd66538a686eafa0e4fb977aa0989ed19fe2079f7 /n/ref-dump /n/model.gguf ...
# (.native/model.gguf: the Q4_K_M GGUF; Docker can only mount folders under the workspace).
set -euo pipefail
LLAMA_SHA=5aeac37a35b44fde4bdffaec9159f2fcb253b622
cd "$(dirname "$0")/.."
export PATH="$PATH:/c/Program Files/Docker/Docker/resources/bin"
mkdir -p .native
OUT=$(cygpath -w "$PWD/.native" 2>/dev/null || echo "$PWD/.native")
SRC=$(cygpath -w "$PWD/engine/native" 2>/dev/null || echo "$PWD/engine/native")
MSYS_NO_PATHCONV=1 docker run --rm -v "$OUT:/out" -v "$SRC:/src:ro" emscripten/emsdk:4.0.20@sha256:460fff8f8ac87e11b16447fbd66538a686eafa0e4fb977aa0989ed19fe2079f7 bash -euc "
  mkdir /l && cd /l && git init -q && git remote add origin https://github.com/ggml-org/llama.cpp
  git fetch -q --depth 1 origin $LLAMA_SHA && git checkout -q FETCH_HEAD
  cmake -B b -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF > /dev/null
  cmake --build b --target llama -j8 2>&1 | tail -1
  g++ -O2 -std=c++17 /src/ref-dump.cpp -Iinclude -Iggml/include \
    b/src/libllama.a \$(find b/ggml -name 'libggml*.a' | sort -r) -lpthread -o /out/ref-dump
"
ls -la .native/ref-dump
