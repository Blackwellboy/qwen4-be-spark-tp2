#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-BE on two DGX Sparks (vLLM TP2). Run on the head Spark after ./setup.sh.
# usage: ./serve.sh [fast|throughput|max|single|stop]
#   fast        up to 16 users at once (default)        throughput  up to 64 users at once
#   max         up to 128 users at once (smaller GPU share and prefill batch, or the memory guard stops it)
#   single      this Spark only, up to 32 users          stop        stop both Sparks
# OpenAI API on http://127.0.0.1:8000/v1, model name qwen-4 (set PORT=... to change).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/.env"
cd "$HERE/claidler"
# Our NVFP4 experts load as they are (Humming W4A16 kernels); the dense trunk is turned into NVFP4 weight-only at load
# time and the output head into FP8 (qc-trunk4.json). DFlash2 drafts 7 tokens a round; KV cache is NVFP4.
export MODEL_DIR="$MODELS/Qwen4-35B-A3B-BE-NVFP4" DFLASH_DIR="$MODELS/${DDIR:-Qwen4-35B-A3B-Dflash2}" \
       QUANT_CONFIG_OVERRIDE="$(cat "$HERE/qc-trunk4.json")" MOE_BACKEND=humming
case "${1:-fast}" in
  fast)       MAX_SEQS=16 WORKER_HOST="$WORKER" exec ./start.sh --lossless ;;
  throughput) MAX_SEQS=64 WORKER_HOST="$WORKER" exec ./start.sh --lossless ;;
  max)        MAX_SEQS=128 GPU_UTIL=0.60 MAX_BATCHED=4096 WORKER_HOST="$WORKER" exec ./start.sh --lossless ;;
  single)     MAX_SEQS=32 exec ./start.sh --lossless --single ;;
  stop)       WORKER_HOST="$WORKER" exec ./stop.sh ;;
  *) echo "usage: ./serve.sh [fast|throughput|max|single|stop]" >&2; exit 2 ;;
esac
