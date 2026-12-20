#!/usr/bin/env bash
# Serve a model with TensorRT-LLM's OpenAI-compatible server (Linux, Ampere or newer).
#   scripts/serve_trtllm.sh <hf-model-or-checkpoint> <port> <gpu-index> [extra args...]
# FP8 needs an Ada (L4, RTX 4090) or Hopper GPU, and an FP8 checkpoint (pre-quantized, or made with
# NVIDIA Model Optimizer). Week 3: confirm the exact flags for tool calling against the installed
# TensorRT-LLM version (`trtllm-serve --help`) before the measured run.
set -euo pipefail
MODEL=$1; PORT=$2; GPU=$3; shift 3
CUDA_VISIBLE_DEVICES=$GPU nohup trtllm-serve "$MODEL" --host 0.0.0.0 --port "$PORT" "$@" \
  > "trtllm_${PORT}.log" 2>&1 &
echo "TensorRT-LLM starting on port $PORT (GPU $GPU), log: trtllm_${PORT}.log"
