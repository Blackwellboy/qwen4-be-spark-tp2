#!/bin/bash
# Start Qwen4-35B-A3B-BE on two DGX Sparks (Hibana tensor parallel). Run on the head Spark.
# usage: PEER=<worker fabric IP> serve-tp2.sh [fast|throughput]
#   fast        one to four users: DFlash2, depth 7 (default)
#   throughput  many users: MTP, up to 128 requests
# OpenAI/Anthropic API on http://127.0.0.1:30008
set -euo pipefail
: "${PEER:?set PEER to the address of the worker Spark on the RoCE link}"
PROFILE=${1:-fast}
cd /srv/qtp/hibana
export HIBANA_TP_PEER=$PEER HIBANA_TP_SKIP_COPY=1 HIBANA_HF_CACHE=/srv/qtp/hfcache HF_HUB_OFFLINE=1 \
       HIBANA_RESULTS=/srv/qtp/results HIBANA_SSD=0 HIBANA_KV_FORMAT=fp8
if [ "$PROFILE" = throughput ]; then
  exec env HIBANA_MAX_BATCH=128 HIBANA_SPEC_DEPTHS=16:3,32:3,64:3,128:3 .venv/bin/hibana serve qwen4 --tp 2 --throughput
else
  exec env HIBANA_SPEC=7 .venv/bin/hibana serve qwen4 --tp 2
fi
