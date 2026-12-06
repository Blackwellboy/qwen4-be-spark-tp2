#!/bin/bash
# Run on BOTH Sparks. Hibana's two-Spark mode needs the checkout, venv and model cache at the same paths on both.
# usage: setup-node.sh /path/to/Qwen4-35B-A3B-BE-NVFP4 /path/to/Qwen4-35B-A3B-Dflash2
set -euo pipefail
MODEL=$(readlink -f "$1"); DRAFT=$(readlink -f "$2"); R=/srv/qtp
sudo mkdir -p $R && sudo chown "$(id -u):$(id -g)" $R
mkdir -p $R/models $R/results $R/hfcache/hub
ln -sfn "$MODEL" $R/models/ours; ln -sfn "$DRAFT" $R/models/dflash2
# Hibana pins the stock RadixArk repos; point those snapshot folders at our files (no hash checks on the files).
S=$R/hfcache/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7
D=$R/hfcache/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
mkdir -p $S $D
for f in $R/models/ours/*; do ln -sfn "$f" "$S/$(basename "$f")"; done
for f in $R/models/dflash2/*; do ln -sfn "$f" "$D/$(basename "$f")"; done
# Both RoCE twins need an IPv4 address (Hibana's RDMA all-reduce uses both). Example for the second twin:
#   sudo nmcli device set enP2p1s0f0np0 managed no; sudo ip addr add 192.168.111.X/24 dev enP2p1s0f0np0
ip -br addr show | grep -E "enp1s0f0np0|enP2p1s0f0np0"
echo "vm.compaction_proactiveness=$(cat /proc/sys/vm/compaction_proactiveness) (want 0)"
