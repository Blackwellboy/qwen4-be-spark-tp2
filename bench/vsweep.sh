#!/usr/bin/env bash
# Internal sweep script used on 7 Dec (paths are our lab layout: /srv/qtp on spark-head, worker spark-worker). Kept for reference.
# vLLM TP2 sweep on spark-head (head) + spark-worker (worker). usage: vsweep.sh NAME "ENV=VAL ..." [NAME "ENV..."]...
# Base = winning build (our NVFP4 experts, humming MoE, trunk NVFP4 at load, DFlash2 k=7, NVFP4 KV, 16 seats).
set -u
WORKER=${WORKER:-192.0.2.14}            # worker address on the ConnectX-7 link
WORKER_SSH=${WORKER_SSH:-spark-worker}  # ssh name of the worker Spark
cd /srv/qtp/claidler
cool() { while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -ge 72 ] || \
               [ "$(ssh "$WORKER_SSH" nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -ge 72 ]; do sleep 20; done; }
while [ $# -ge 2 ]; do
  name=$1; envs=$2; shift 2
  cool
  echo "=== $name: $envs"
  qc=$(echo "$envs" | grep -oP "QC=\K\S+"); env QUANT_CONFIG_OVERRIDE="$(cat ${qc:-qc-trunk.json})" MOE_BACKEND=humming WORKER_HOST=$WORKER \
      MODEL_DIR=/srv/qtp/models/ours-nvfp4 DFLASH_DIR=/srv/qtp/models/dflash2 $envs ./start.sh --lossless 2>&1 | grep -E "ready in|ERROR" | head -3
  if ! curl -s -m5 localhost:8000/v1/models | grep -q qwen; then
      docker logs qwen4-vllm 2>&1 | grep -iE "error" | grep -v "^ " | tail -3 | cut -c1-200; continue; fi
  (cd /srv/qtp && python3 tpbench.py http://127.0.0.1:8000 qwen-4 "vs-$name" /srv/qtp/runs.jsonl --one --users 4,16 --reps 1 2>&1 | grep -v DONE)
  echo "temps: head $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) worker $(ssh "$WORKER_SSH" nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)"
done
docker stop qwen4-vllm >/dev/null 2>&1; ssh "$WORKER_SSH" 'docker rm -f qwen4-vllm' >/dev/null 2>&1
echo SWEEPDONE
