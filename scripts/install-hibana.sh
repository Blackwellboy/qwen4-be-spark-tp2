#!/bin/bash
# Run on the head Spark (rank 0) only: the launcher mirrors the checkout and venv to the peer.
set -euo pipefail
cd /srv/qtp && git clone https://github.com/sharar-project/hibana && cd hibana
git checkout 8969714
git am "$(dirname "$(readlink -f "$0")")"/../patches/*.patch
~/.local/bin/uv sync --frozen
