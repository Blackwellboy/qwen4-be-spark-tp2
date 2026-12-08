#!/usr/bin/env bash
# One-time setup for Qwen4-35B-A3B-BE on two DGX Sparks (vLLM tensor parallel). Run on the head Spark.
# usage: WORKER=<worker address on the ConnectX-7 link> ./setup.sh [models dir, default ~/models]
# Needs: passwordless ssh head -> worker, Docker on both, ~50 GB free on a LOCAL disk on both
# (the worker gets the same path with its own $HOME).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${WORKER:?set WORKER to the address of the worker Spark on the ConnectX-7 link, e.g. WORKER=192.168.110.14}"
MODELS="${1:-$HOME/models}"; mkdir -p "$MODELS"; MODELS="$(cd "$MODELS" && pwd)"
CLAIDLER_COMMIT=6459eeb
IMAGE=vllm/vllm-openai:qwen4
WEIGHTS=BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4
DRAFT="${DRAFT:-BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2}"   # our drafter matched to BE; DRAFT=RadixArk/Qwen4-35B-A3B-Dflash2 for the stock one
WDIR="Qwen4-35B-A3B-BE-NVFP4"; DDIR="${DRAFT##*/}"
WORKER_HOME="$(ssh -o BatchMode=yes "$WORKER" 'echo $HOME')"
WORKER_MODELS="${MODELS/#$HOME/$WORKER_HOME}"

# claidler's two-Spark vLLM launcher at the tested commit, plus our patch
[ -d "$HERE/claidler" ] || git clone -q https://github.com/claidler/qwen4-35b-a3b-dgx-spark "$HERE/claidler"
git -C "$HERE/claidler" fetch -q origin && git -C "$HERE/claidler" checkout -q -f "$CLAIDLER_COMMIT"
git -C "$HERE/claidler" apply "$HERE/patches/0001-claidler-start-quant-override-timeout-num-spec.patch"

# vLLM image on both Sparks
docker pull -q "$IMAGE"
ssh -o BatchMode=yes "$WORKER" "docker pull -q $IMAGE"

# Weights and drafter on both Sparks (hf CLI in a private venv if missing)
HF="$(command -v hf || true)"
if [ -z "$HF" ]; then
  [ -x "$HERE/.venv/bin/hf" ] || { python3 -m venv "$HERE/.venv" && "$HERE/.venv/bin/pip" install -q -U huggingface_hub; }
  HF="$HERE/.venv/bin/hf"
fi
have() { # every shard the index names is present (lets you reuse weights you already have)
  python3 - "$1" <<'PY'
import json, os, sys
d = sys.argv[1]; p = os.path.join(d, "model.safetensors.index.json")
ok = os.path.exists(p) and all(os.path.exists(os.path.join(d, f)) for f in set(json.load(open(p))["weight_map"].values()))
sys.exit(0 if ok else 1)
PY
}
have "$MODELS/$WDIR" || "$HF" download "$WEIGHTS" --local-dir "$MODELS/$WDIR"
[ -f "$MODELS/$DDIR/model.safetensors" ] || "$HF" download "$DRAFT" --local-dir "$MODELS/$DDIR"
if ssh -o BatchMode=yes "$WORKER" "[ -f '$WORKER_MODELS/$WDIR/config.json' ] && [ -f '$WORKER_MODELS/$DDIR/model.safetensors' ]"; then
  echo "worker already has the weights at $WORKER_MODELS"
else
  echo "copying weights to the worker ($WORKER:$WORKER_MODELS) over the ConnectX-7 link"
  ssh -o BatchMode=yes "$WORKER" "mkdir -p '$WORKER_MODELS'"
  rsync -aL --info=progress2 --exclude .cache "$MODELS/$WDIR" "$MODELS/$DDIR" "$WORKER:$WORKER_MODELS/"
fi

printf 'WORKER=%q\nMODELS=%q\nDDIR=%q\n' "$WORKER" "$MODELS" "$DDIR" > "$HERE/.env"
echo "ready: ./serve.sh   (OpenAI API on http://127.0.0.1:8000/v1, model qwen-4)"
