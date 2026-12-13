#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server for DynaKRAG backbones.
# Usage:
#   bash scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct 8000
#   bash scripts/serve_vllm.sh meta-llama/Llama-3.1-8B-Instruct 8001

set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${2:-8000}"
TP_SIZE="${TP_SIZE:-1}"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype auto
