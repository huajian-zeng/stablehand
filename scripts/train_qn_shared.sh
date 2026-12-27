#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
RUN=${RUN:-qn_shared}
exec "$PYTHON" -m train.train_hand \
    --config configs/train_qn_hot3d.json configs/train_qn_arctic.json \
    --save_dir "outputs/train/$RUN" "$@"
