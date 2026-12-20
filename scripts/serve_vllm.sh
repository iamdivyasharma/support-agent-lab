#!/usr/bin/env bash
# Serve a model with vLLM's OpenAI-compatible server, with tool calling on.
#   scripts/serve_vllm.sh <hf-model-id> <port> <gpu-index> [extra vllm args...]
# Examples:
#   scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct-AWQ 8001 0 --dtype half          # T4: no bf16
#   scripts/serve_vllm.sh Qwen/Qwen2.5-3B-Instruct 8000 1 --dtype half
#   scripts/serve_vllm.sh <model> 8000 0 --quantization fp8                          # Ada/Hopper only
set -euo pipefail
MODEL=$1; PORT=$2; GPU=$3; shift 3
CUDA_VISIBLE_DEVICES=$GPU nohup vllm serve "$MODEL" --port "$PORT" \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-prefix-caching "$@" > "vllm_${PORT}.log" 2>&1 &
echo "vLLM starting on port $PORT (GPU $GPU), log: vllm_${PORT}.log"
