#!/usr/bin/env bash
# Our fastest two-Spark build: vLLM (claidler/qwen4-35b-a3b-dgx-spark @6459eeb + patches/0003) serving our
# Qwen4-35B-A3B-BE NVFP4 checkpoint (our own calibrated mixed-precision experts, used as-is) with the dense trunk
# (attention, linear attention, shared expert) quantized to NVFP4 weight-only at load and an FP8 lm_head, DFlash2 k=7,
# RoCEnante all-reduce on both ConnectX-7 rails, NVFP4 KV. Run on the head Spark.
#
# usage: PEER=<worker IP> MODEL_DIR=/path/to/BE-NVFP4 DFLASH_DIR=/path/to/RadixArk-Dflash2 \
#        CLAIDLER=/path/to/claidler-clone scripts/serve-vllm-tp2.sh [fast|throughput|single]
#   fast       up to 16 users (default)      throughput  up to 64 users      single  one Spark, up to 32 users
# Both Sparks need the weights at the same path. If the worker only has them on a slow NAS, vLLM's load times out:
# share the head's local copy over the RoCE link instead (read-only NFS, ~1.5 GB/s):
#   head:   sudo exportfs -o ro,async,no_subtree_check,fsid=4243 <worker IP>:$MODEL_DIR
#   worker: sudo mount -t nfs -o ro,vers=4.2,nconnect=8 <head IP>:$MODEL_DIR /mnt/be-nvfp4 && ln -sfn /mnt/be-nvfp4 $MODEL_DIR
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-fast}
: "${CLAIDLER:?set CLAIDLER to the claidler clone}" "${MODEL_DIR:?}" "${DFLASH_DIR:?}"
cd "$CLAIDLER"
git apply --check "$HERE/../patches/0003-claidler-start-quant-override-and-timeout.patch" 2>/dev/null &&
    git apply "$HERE/../patches/0003-claidler-start-quant-override-and-timeout.patch"
export QUANT_CONFIG_OVERRIDE="$(cat "$HERE/qc-trunk4.json")" MOE_BACKEND_OVERRIDE=auto MODEL_DIR DFLASH_DIR
case "$MODE" in
    fast)       MAX_SEQS=16 WORKER_HOST="${PEER:?}" ./start.sh --lossless ;;
    throughput) MAX_SEQS=64 WORKER_HOST="${PEER:?}" ./start.sh --lossless ;;
    single)     MAX_SEQS=32 ./start.sh --lossless --single ;;
    *) echo "mode: fast | throughput | single" >&2; exit 2 ;;
esac
