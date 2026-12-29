#!/usr/bin/env bash
# Build ergo-fast C++/CUDA sm_121a engine, MoE/Prefill kernel libraries, and pure-Rust ergo-serve.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "[build] Compiling C++/CUDA sm_121a engine + unit tests..."
make -j"$(nproc 2>/dev/null || echo 4)" all kernels

echo "[build] Compiling zero-dependency Rust OpenAI server (ergo-serve)..."
(cd front && cargo build --release)
cp -f front/target/release/ergo-serve build/ergo-serve

echo "[build] Done:"
ls -lh build/ergo-serve build/libergo_fast.so lib/*.so
